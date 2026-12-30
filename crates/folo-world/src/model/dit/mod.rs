//! Native Diffusion Transformer (DiT) world model backbone ([`DiTWorldModel`]) and latent-space
//! wrapper ([`LatentDiTWorldModel`]) implementing [`WorldModel`] and [`folo_nn::Module`].
//!
//! Built directly on `folo-nn`'s [`folo_nn::AdaLNZero`], [`folo_nn::RoPE2d`],
//! [`folo_nn::MultiHeadAttention`] (`qk_norm = true`), [`folo_nn::LayerNorm`], [`folo_nn::FiLM`],
//! [`Conv2d`], and [`Linear`] with SwiGLU feed-forward blocks, optional midpoint recurrent memory
//! ([`crate::SpatialMemoryCell`] ConvGRU or [`crate::DeltaMemoryCell`] DeltaNet), and optional
//! token-pooled symlog reward & done heads.
//!
//! Every parameter and precomputed table (`SinusoidalTimeEmbedding::freqs`, `RoPE2d::{cos_h, sin_h,
//! cos_w, sin_w}`) is registered via [`folo_nn::Module`], so moving the model to GPU performs zero host
//! uploads during forward passes, compiles cleanly to `wasm32-unknown-unknown`, and replays under
//! [`folo_gpu::ForwardPlans::run_many`].

pub mod blocks;
pub mod config;

use std::sync::Arc;

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, is_grad_enabled};
use folo_nn::{
    Conv2d, Conv2dConfig, FiLM, Forward, LayerNorm, Linear, LoopedStepModulator, ManifoldHyperConnect, RoPE2d,
};

use super::blocks::CondEmbed;
use super::{
    BottleneckMemory, VelocityOutput, VelocityRequest, WorldModel, checkpoint_block_rope, fused_ops,
    impl_latent_world_model, match_dtype_into, step_bottleneck_memory, validate_latent_vae_pair,
    validate_xt_and_context, zero_linear,
};
use crate::codec::clone_module_structure;
use crate::config::WorldModelConfig;
use crate::error::{Result, WorldError};
use crate::vae::WorldVae;

pub use blocks::{DiTAttention, DiTBlock, DiTRewardDoneHead, SwiGluFfn};
use config::validate_attention_score_budget;
pub use config::{DEFAULT_DIT_MLP_RATIO, DiTScale, DiTWorldConfig};

#[allow(clippy::too_many_arguments)]
fn run_dit_block(
    block: &Arc<DiTBlock>,
    rope: &Arc<RoPE2d>,
    x: Tensor,
    cond: &Tensor,
    [grid_h, grid_w]: [usize; 2],
    ckpt: bool,
    streams: bool,
    req: &mut VelocityRequest<'_>,
) -> Result<Tensor> {
    if ckpt && is_grad_enabled() {
        checkpoint_block_rope(block, rope, &[&x, cond], move |b, r, xs| {
            // Checkpoint forward runs under `with_no_grad` while backward recomputation runs under
            // `with_grad`; disable inference-only fused world ops so both passes execute identically.
            fused_ops::with_fused_world_ops_disabled(|| {
                if streams {
                    b.forward_streams(&xs[0], &xs[1], r, grid_h, grid_w)
                } else {
                    b.forward(&xs[0], &xs[1], r, grid_h, grid_w)
                }
            })
        })
    } else {
        let m = req.norm(&block.adaln, cond)?;
        if streams {
            block.forward_streams_projected_owned(x, m, rope, grid_h, grid_w)
        } else {
            block.forward_projected_owned(x, m, rope, grid_h, grid_w)
        }
    }
}

/// Run a contiguous slice of single-stream [`DiTBlock`]s in GPU inference mode, pipelining each
/// block's FFN gated residual directly into the next block's `norm1` AdaLN (or `final_adaln` on the
/// very last block with `write_x = false`).
#[allow(clippy::too_many_arguments)]
fn run_dit_blocks_pipelined(
    blocks: &[Arc<DiTBlock>],
    rope: &RoPE2d,
    mut x: Tensor,
    cond: &Tensor,
    [grid_h, grid_w]: [usize; 2],
    final_adaln: Option<(&LayerNorm, &Tensor, &Tensor)>,
    req: &mut VelocityRequest<'_>,
) -> Result<(Option<Tensor>, Option<Tensor>)> {
    if blocks.is_empty() {
        return Ok((Some(x), None));
    }
    let mut cur_m = req.norm(&blocks[0].adaln, cond)?;
    let mut pre_normed: Option<Tensor> = None;
    for i in 0..blocks.len() {
        if i + 1 < blocks.len() {
            let next_blk = &blocks[i + 1];
            let next_m = req.norm(&next_blk.adaln, cond)?;
            let (x_next, h_next) = blocks[i].forward_projected_pipelined(
                x,
                pre_normed,
                cur_m,
                Some((&next_blk.norm1, &next_m.scale_msa, &next_m.shift_msa, true)),
                rope,
                grid_h,
                grid_w,
            )?;
            x = x_next.expect("intermediate pipelined block writes x_out");
            pre_normed = h_next;
            cur_m = next_m;
        } else {
            let tail = final_adaln.map(|(n, sc, sh)| (n, sc, sh, false));
            return blocks[i].forward_projected_pipelined(x, pre_normed, cur_m, tail, rope, grid_h, grid_w);
        }
    }
    unreachable!()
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

/// Native Diffusion Transformer (DiT) world model implementing [`WorldModel`] and [`folo_nn::Module`].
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

        let loop_mod = (config.loop_steps > 1)
            .then(|| LoopedStepModulator::new(config.loop_steps, config.time_dim(), d, rng))
            .transpose()?;
        let ffn_hidden = config.ffn_hidden_dim();
        let blocks = (0..config.depth)
            .map(|layer_idx| {
                Ok(Arc::new(DiTBlock::new_configured(
                    d,
                    d,
                    config.num_heads,
                    ffn_hidden,
                    config.diff_attn,
                    config.mhc_streams,
                    layer_idx,
                    rng,
                )?))
            })
            .collect::<Result<Vec<_>>>()?;
        let spatial_memory = (config.base.memory_channels > 0)
            .then(|| BottleneckMemory::new(config.base.memory_kind, d, config.base.memory_channels, rng))
            .transpose()?;
        let final_norm = LayerNorm::new(d)?.affine(false);
        let final_film = FiLM::new(d, d)?;
        // Zero-initialise unpatchify projection so initial residual `delta = 0` (`x1_hat = (1 - tau) * c_last`).
        let final_proj = zero_linear(d, c_z * p * p)?;
        let reward_done_head =
            config.base.predict_reward_done.then(|| DiTRewardDoneHead::new(d, d, rng)).transpose()?;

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
        clone_module_structure(
            || Self::new(self.config.clone(), &mut Rng::seed(seed)),
            self.weight_dtype(),
            self.device(),
        )
    }
}

folo_nn::impl_module_children!(DiTWorldModel =>
    patch_embed, cond_embed, (deref "rope2d": rope2d), (opt loop_mod),
    (each deref "blocks.": blocks),
    (opt spatial_memory), final_norm, final_film, final_proj, (opt reward_done_head),
);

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

    fn supports_deferred_scoring(&self) -> bool {
        true
    }

    fn supports_variable_batch(&self) -> bool {
        true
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
        invalid_if!(
            h_p > self.rope2d.max_h() || w_p > self.rope2d.max_w(),
            "DiTWorldModel: patch grid {h_p}x{w_p} exceeds precomputed RoPE2d max {}x{}",
            self.rope2d.max_h(),
            self.rope2d.max_w()
        );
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
        let mid_idx = self.blocks.len().div_ceil(2);
        let mhc = self.config.mhc_streams >= 2;
        let s = self.config.mhc_streams;
        let (state, lanes) = {
            let tokens = req.stem(&self.patch_embed, |grid| {
                Ok(grid.reshape([b, d, n_tokens])?.transpose(1, 2)?.contiguous()?)
            })?;
            let lanes = tokens.dims()[0];
            let state = if mhc { ManifoldHyperConnect::expand_streams(&tokens, s)? } else { tokens };
            (state, lanes)
        };
        let mut memory_out = None;
        let use_pipelined = fused_ops::fused_world_ops_enabled()
            && !is_grad_enabled()
            && folo_core::autocast_dtype().is_none()
            && !mhc
            && state.device().is_gpu();
        let mut state = Some(state);
        let mut h_final_pipelined: Option<Tensor> = None;

        for loop_step in 0..self.config.loop_steps {
            let is_last_loop = loop_step + 1 == self.config.loop_steps;
            let mut cur = state.take().expect("state present at loop start");
            if let Some(lm) = &self.loop_mod {
                cur = if mhc {
                    lm.modulate_3d(&cur.reshape([lanes * s, n_tokens, d])?, loop_step)?
                        .reshape([lanes, s, n_tokens, d])?
                } else {
                    lm.modulate_3d(&cur, loop_step)?
                };
            }
            let run_mem_here = loop_step == 0 && self.spatial_memory.is_some();
            if use_pipelined && !run_mem_here {
                if is_last_loop && !self.blocks.is_empty() {
                    let (final_scale, final_shift) = req.film(&self.final_film, &cond)?;
                    let (_, h_fin) = run_dit_blocks_pipelined(
                        &self.blocks,
                        &self.rope2d,
                        cur,
                        &cond,
                        [h_p, w_p],
                        Some((&self.final_norm, &final_scale, &final_shift)),
                        &mut req,
                    )?;
                    h_final_pipelined = h_fin;
                    break;
                }
                let (x_next, _) = run_dit_blocks_pipelined(
                    &self.blocks,
                    &self.rope2d,
                    cur,
                    &cond,
                    [h_p, w_p],
                    None,
                    &mut req,
                )?;
                state = x_next;
                continue;
            }
            if use_pipelined {
                let (x_mid, _) = run_dit_blocks_pipelined(
                    &self.blocks[..mid_idx],
                    &self.rope2d,
                    cur,
                    &cond,
                    [h_p, w_p],
                    None,
                    &mut req,
                )?;
                cur = x_mid.expect("pre-memory slice writes state");
            } else {
                for blk in &self.blocks[..mid_idx] {
                    cur = run_dit_block(blk, &self.rope2d, cur, &cond, [h_p, w_p], ckpt, mhc, &mut req)?;
                }
            }
            if run_mem_here && let Some(cell) = &self.spatial_memory {
                let (saved, feat_grid) = if mhc {
                    let collapsed = ManifoldHyperConnect::collapse_streams(&cur)?;
                    let grid = collapsed.transpose(1, 2)?.contiguous()?.reshape([lanes, d, h_p, w_p])?;
                    (Some((cur, collapsed)), grid)
                } else {
                    let grid = cur.transpose(1, 2)?.contiguous()?.reshape([lanes, d, h_p, w_p])?;
                    (None, grid)
                };
                let (fused, h_next) =
                    step_bottleneck_memory(cell, &req, &feat_grid, memory, b, [h_p, w_p], "DiTWorldModel")?;
                drop(feat_grid);
                let fused_tok = fused.reshape([lanes, d, n_tokens])?.transpose(1, 2)?.contiguous()?;
                drop(fused);
                cur = match saved {
                    Some((streams, mem_tok)) => {
                        let delta = match_dtype_into(fused_tok, streams.dtype())?
                            .sub(&match_dtype_into(mem_tok, streams.dtype())?)?;
                        streams.add(&delta.unsqueeze(1)?)?
                    }
                    None => fused_tok,
                };
                memory_out = Some(h_next);
            }
            if use_pipelined {
                if is_last_loop && !self.blocks[mid_idx..].is_empty() {
                    let (final_scale, final_shift) = req.film(&self.final_film, &cond)?;
                    let (_, h_fin) = run_dit_blocks_pipelined(
                        &self.blocks[mid_idx..],
                        &self.rope2d,
                        cur,
                        &cond,
                        [h_p, w_p],
                        Some((&self.final_norm, &final_scale, &final_shift)),
                        &mut req,
                    )?;
                    h_final_pipelined = h_fin;
                    break;
                }
                let (x_next, _) = run_dit_blocks_pipelined(
                    &self.blocks[mid_idx..],
                    &self.rope2d,
                    cur,
                    &cond,
                    [h_p, w_p],
                    None,
                    &mut req,
                )?;
                state = x_next;
            } else {
                for blk in &self.blocks[mid_idx..] {
                    cur = run_dit_block(blk, &self.rope2d, cur, &cond, [h_p, w_p], ckpt, mhc, &mut req)?;
                }
                state = Some(cur);
            }
        }

        // Final AdaLN + optional reward/done head + zero-init unpatchify projection.
        let h_final = match h_final_pipelined {
            Some(h) => h,
            None => {
                let s_cur = state.expect("non-pipelined path produces state");
                let tokens = if mhc {
                    let collapsed = ManifoldHyperConnect::collapse_streams(&s_cur)?;
                    drop(s_cur);
                    collapsed
                } else {
                    s_cur
                };
                let (final_scale, final_shift) = req.film(&self.final_film, &cond)?;
                self.final_norm.forward_adaln(&tokens, Some(&final_scale), Some(&final_shift))?
            }
        };
        let (reward, done_logits) = match self.reward_done_head.as_ref().filter(|_| req.need_heads) {
            Some(head) => req.heads(|s| head.forward(&h_final.narrow(0, s, b)?, &cond.narrow(0, s, b)?))?,
            None => (None, None),
        };
        drop(cond);
        let patches = self.final_proj.forward(&h_final)?;
        drop(h_final);
        let delta = unpatchify(&patches, lanes, c_z, h_p, w_p, p)?;
        drop(patches);
        Ok(VelocityOutput {
            velocity: req.velocity(&delta, self.config.base.context_len)?,
            reward,
            done_logits,
            memory_out,
        })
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
        invalid_if!(
            lw < p || lh < p || !lw.is_multiple_of(p) || !lh.is_multiple_of(p),
            "LatentDiTWorldModel: latent spatial size {lw}x{lh} must be >= patch_size ({p}) and divisible by {p}"
        );
        invalid_if!(
            (lw / p) > dit.rope2d.max_w() || (lh / p) > dit.rope2d.max_h(),
            "LatentDiTWorldModel: latent patch grid {}x{} exceeds precomputed RoPE2d max {}x{}",
            lh / p,
            lw / p,
            dit.rope2d.max_h(),
            dit.rope2d.max_w()
        );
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

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;
    use crate::config::WorldActionConfig;

    #[test]
    fn dit_owned_blocks_preserve_live_outputs_and_backward_parity() -> Result<()> {
        for mhc_streams in [0usize, 2] {
            let mut rng = Rng::seed(4100 + mhc_streams as u64);
            let mut cfg = DiTWorldConfig::from_scale(
                DiTScale::TinyTest,
                [16, 16],
                2,
                WorldActionConfig::Discrete { num_actions: 3 },
            )
            .with_patch_size(4);
            cfg.mhc_streams = mhc_streams;
            cfg.base = cfg.base.with_memory_channels(8).with_reward_done(true);
            let mut model = DiTWorldModel::new(cfg, &mut rng)?;
            {
                let _ng = folo_core::no_grad();
                let w = &model.final_proj.weight;
                w.copy_from(&Tensor::randn(w.dims(), 0.0, 0.05, &mut rng))?;
            }
            super::super::assert_pooled_and_checkpoint_parity(
                &mut model,
                DiTWorldModel::set_grad_checkpoint,
                16,
                0.4,
                [1, 2],
                false,
                &mut rng,
                &format!("dit mhc={mhc_streams}"),
            )?;
        }
        Ok(())
    }
}

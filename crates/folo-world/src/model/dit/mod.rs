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
    Module, RoPE2d,
};

use super::blocks::CondEmbed;
use super::{
    BottleneckMemory, VelocityOutput, VelocityRequest, WorldModel, checkpoint_block_rope,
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
            if streams {
                b.forward_streams(&xs[0], &xs[1], r, grid_h, grid_w)
            } else {
                b.forward(&xs[0], &xs[1], r, grid_h, grid_w)
            }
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
        clone_module_structure(
            || Self::new(self.config.clone(), &mut Rng::seed(seed)),
            self.weight_dtype(),
            self.device(),
        )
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
        let (mut state, lanes) = {
            let tokens = req.stem(&self.patch_embed, |grid| {
                Ok(grid.reshape([b, d, n_tokens])?.transpose(1, 2)?.contiguous()?)
            })?;
            let lanes = tokens.dims()[0];
            let state = if mhc { ManifoldHyperConnect::expand_streams(&tokens, s)? } else { tokens };
            (state, lanes)
        };
        let mut memory_out = None;

        for loop_step in 0..self.config.loop_steps {
            if let Some(lm) = &self.loop_mod {
                state = if mhc {
                    lm.modulate_3d(&state.reshape([lanes * s, n_tokens, d])?, loop_step)?
                        .reshape([lanes, s, n_tokens, d])?
                } else {
                    lm.modulate_3d(&state, loop_step)?
                };
            }
            for blk in &self.blocks[..mid_idx] {
                state = run_dit_block(blk, &self.rope2d, state, &cond, [h_p, w_p], ckpt, mhc, &mut req)?;
            }
            if loop_step == 0
                && let Some(cell) = &self.spatial_memory
            {
                let (next_state, h_next) = if mhc {
                    let mem_tok = ManifoldHyperConnect::collapse_streams(&state)?;
                    let (fused, h_next) = {
                        let feat_grid =
                            mem_tok.transpose(1, 2)?.contiguous()?.reshape([lanes, d, h_p, w_p])?;
                        step_bottleneck_memory(
                            cell,
                            &req,
                            &feat_grid,
                            memory,
                            b,
                            [h_p, w_p],
                            "DiTWorldModel",
                        )?
                    };
                    let fused_tok = fused.reshape([lanes, d, n_tokens])?.transpose(1, 2)?.contiguous()?;
                    drop(fused);
                    let delta = match_dtype_into(fused_tok, state.dtype())?
                        .sub(&match_dtype_into(mem_tok, state.dtype())?)?;
                    (state.add(&delta.unsqueeze(1)?)?, h_next)
                } else {
                    let (fused, h_next) = {
                        let feat_grid = state.transpose(1, 2)?.contiguous()?.reshape([lanes, d, h_p, w_p])?;
                        drop(state);
                        step_bottleneck_memory(
                            cell,
                            &req,
                            &feat_grid,
                            memory,
                            b,
                            [h_p, w_p],
                            "DiTWorldModel",
                        )?
                    };
                    let fused_tok = fused.reshape([lanes, d, n_tokens])?.transpose(1, 2)?.contiguous()?;
                    (fused_tok, h_next)
                };
                state = next_state;
                memory_out = Some(h_next);
            }
            for blk in &self.blocks[mid_idx..] {
                state = run_dit_block(blk, &self.rope2d, state, &cond, [h_p, w_p], ckpt, mhc, &mut req)?;
            }
        }

        // Final AdaLN + optional reward/done head + zero-init unpatchify projection.
        let h_final = {
            let tokens = if mhc {
                let collapsed = ManifoldHyperConnect::collapse_streams(&state)?;
                drop(state);
                collapsed
            } else {
                state
            };
            let (final_scale, final_shift) = req.film(&self.final_film, &cond)?;
            self.final_norm.forward_adaln(&tokens, Some(&final_scale), Some(&final_shift))?
        };
        let (reward, done_logits) = match self.reward_done_head.as_ref().filter(|_| req.need_heads) {
            Some(head) => {
                req.heads(|start| head.forward(&h_final.narrow(0, start, b)?, &cond.narrow(0, start, b)?))?
            }
            None => (None, None),
        };
        drop(cond);
        let delta = {
            let patches = self.final_proj.forward(&h_final)?;
            drop(h_final);
            unpatchify(&patches, lanes, c_z, h_p, w_p, p)?
        };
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
        let bits = |t: &Tensor| t.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>();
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
                model.final_proj.weight.copy_from(&Tensor::randn(
                    model.final_proj.weight.dims(),
                    0.0,
                    0.05,
                    &mut rng,
                ))?;
            }
            let x1 = Tensor::randn([1, 3, 16, 16], 0.0, 0.5, &mut rng);
            let ctx1 = Tensor::randn([1, 6, 16, 16], 0.0, 0.5, &mut rng);
            let t = Tensor::from_slice(&[0.4f32], [1])?;
            let tau = Tensor::zeros([1]);
            let act = Tensor::from_slice(&[1u32, 2], [1, 2])?;
            let mem1 = Tensor::randn(model.memory_shape(1, [16, 16]).unwrap(), 0.0, 0.2, &mut rng);

            // Verify no_grad pooled execution matches grad forward bit-identically and retains
            // live outputs across a subsequent pooled call.
            let out_grad = model.predict_velocity_with_memory(&x1, &ctx1, &t, &tau, &act, Some(&mem1))?;
            let (out_ng, vb, rb, db, mb) = {
                let _ng = folo_core::no_grad();
                let out = folo_core::cpu::in_pool(|| {
                    model.predict_velocity_with_memory(&x1, &ctx1, &t, &tau, &act, Some(&mem1))
                })?;
                let (vb, rb, db, mb) = (
                    bits(&out.velocity),
                    bits(out.reward.as_ref().unwrap()),
                    bits(out.done_logits.as_ref().unwrap()),
                    bits(out.memory_out.as_ref().unwrap()),
                );
                assert_eq!(vb, bits(&out_grad.velocity));
                assert_eq!(rb, bits(out_grad.reward.as_ref().unwrap()));
                assert_eq!(db, bits(out_grad.done_logits.as_ref().unwrap()));
                assert_eq!(mb, bits(out_grad.memory_out.as_ref().unwrap()));
                let x2 = Tensor::randn([1, 3, 16, 16], 0.0, 0.5, &mut rng);
                let _ = folo_core::cpu::in_pool(|| {
                    model.predict_velocity_with_memory(&x2, &ctx1, &t, &tau, &act, Some(&mem1))
                })?;
                (out, vb, rb, db, mb)
            };
            assert_eq!(bits(&out_ng.velocity), vb);
            assert_eq!(bits(out_ng.reward.as_ref().unwrap()), rb);
            assert_eq!(bits(out_ng.done_logits.as_ref().unwrap()), db);
            assert_eq!(bits(out_ng.memory_out.as_ref().unwrap()), mb);

            // Verify backward pass and grad_checkpoint parity.
            let x_leaf = x1.detach().requires_grad_();
            let o1 = model.predict_velocity_with_memory(&x_leaf, &ctx1, &t, &tau, &act, Some(&mem1))?;
            let loss1 = o1
                .velocity
                .square()?
                .mean_all()?
                .add(&o1.memory_out.as_ref().unwrap().square()?.mean_all()?)?;
            let g1 = loss1.backward()?;
            let dx1 = g1.get(&x_leaf).unwrap().to_vec::<f32>()?;
            assert!(dx1.iter().all(|v| v.is_finite()) && dx1.iter().any(|&v| v.abs() > 1e-6));

            model.set_grad_checkpoint(true);
            let x_ckpt = x1.detach().requires_grad_();
            let o2 = model.predict_velocity_with_memory(&x_ckpt, &ctx1, &t, &tau, &act, Some(&mem1))?;
            let loss2 = o2
                .velocity
                .square()?
                .mean_all()?
                .add(&o2.memory_out.as_ref().unwrap().square()?.mean_all()?)?;
            let g2 = loss2.backward()?;
            let dx2 = g2.get(&x_ckpt).unwrap().to_vec::<f32>()?;
            for (a, b) in dx1.iter().zip(&dx2) {
                assert!((a - b).abs() <= 1e-5, "mhc={mhc_streams} ckpt dx mismatch: {a} vs {b}");
            }
        }
        Ok(())
    }
}

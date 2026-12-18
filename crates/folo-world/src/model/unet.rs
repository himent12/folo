//! 4-level AdaGN + 2-D RoPE attention UNet implementing [`WorldModel`] (`FlowWorldModel`).

use std::sync::Arc;

use folo_core::rng::Rng;
use folo_core::{DType, NormAct, Tensor, is_grad_enabled};
use folo_nn::{Conv2d, Conv2dConfig, FiLM, Forward, GroupNorm, Module, RoPE2d, checkpoint_module};

use super::blocks::{AdaGnResBlock, BottleneckAttnBlock, CondEmbed, RewardDoneHead};
use super::{
    BlockRopePair, BottleneckMemory, VelocityOutput, VelocityRequest, WorldModel, fused_ops, match_dtype,
    prepare_spatial_memory_input, validate_xt_and_context, world_to_nn_err, zero_conv2d,
};
use crate::codec::move_module_to;
use crate::config::WorldModelConfig;
use crate::error::{Result, WorldError};

struct DownLevel {
    blocks: Vec<Arc<AdaGnResBlock>>,
    downsample: Option<Conv2d>,
}

impl Module for DownLevel {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        for (i, blk) in self.blocks.iter().enumerate() {
            f(&format!("b{i}"), blk.as_ref());
        }
        if let Some(ds) = &self.downsample {
            f("down", ds);
        }
    }
}

struct UpStage {
    conv: Conv2d,
}

impl UpStage {
    fn new(in_ch: usize, out_ch: usize, rng: &mut Rng) -> Result<Self> {
        let conv = Conv2d::try_new(Conv2dConfig::new(in_ch, out_ch, 3).padding(1), rng)?;
        Ok(Self { conv })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(y) = folo_core::cpu::try_project_up2x(x, &self.conv.weight, self.conv.bias.as_ref())? {
            return Ok(y);
        }
        Ok(x.conv2d_up2x(&self.conv.weight, self.conv.bias.as_ref())?)
    }
}

impl Module for UpStage {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("conv", &self.conv);
    }
}

struct UpLevel {
    blocks: Vec<Arc<AdaGnResBlock>>,
    upsample: Option<UpStage>,
}

impl Module for UpLevel {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        for (i, blk) in self.blocks.iter().enumerate() {
            f(&format!("b{i}"), blk.as_ref());
        }
        if let Some(us) = &self.upsample {
            f("up", us);
        }
    }
}

fn run_res_block(
    req: &mut VelocityRequest<'_>,
    block: &Arc<AdaGnResBlock>,
    x: &Tensor,
    cond: &Tensor,
    ckpt: bool,
) -> Result<Tensor> {
    if ckpt && is_grad_enabled() {
        let b = Arc::clone(block);
        Ok(checkpoint_module(block.as_ref(), &[x, cond], move |xs| {
            b.forward(&xs[0], &xs[1]).map_err(world_to_nn_err)
        })?)
    } else {
        block.forward_with_film(x, || req.film(&block.film, cond))
    }
}

fn run_attn_block(
    block: &Arc<BottleneckAttnBlock>,
    rope: &Arc<RoPE2d>,
    x: &Tensor,
    ckpt: bool,
) -> Result<Tensor> {
    if ckpt && is_grad_enabled() {
        let pair = BlockRopePair { block: Arc::clone(block), rope: Arc::clone(rope) };
        let b = Arc::clone(block);
        let r = Arc::clone(rope);
        Ok(checkpoint_module(&pair, &[x], move |xs| b.forward(&xs[0], r.as_ref()).map_err(world_to_nn_err))?)
    } else {
        block.forward(x, rope.as_ref())
    }
}

/// 4-level Rectified Flow UNet world model with AdaGN conditioning, 2-D RoPE bottleneck attention,
/// and optional symlog reward & done heads.
///
/// Every parameter and precomputed table (`SinusoidalTimeEmbedding::freqs`, `RoPE2d::{cos_h, sin_h,
/// cos_w, sin_w}`) is registered via [`Module`], so moving the model to GPU performs zero host uploads
/// during forward passes and compiles cleanly under [`folo_gpu::ForwardPlans::run_many`].
pub struct FlowWorldModel {
    config: WorldModelConfig,
    format_spec: u32,
    in_conv: Conv2d,
    pub(super) cond_embed: CondEmbed,
    down_levels: Vec<DownLevel>,
    mid_res1: Arc<AdaGnResBlock>,
    spatial_memory: Option<BottleneckMemory>,
    rope2d: Arc<RoPE2d>,
    mid_attn: Vec<Arc<BottleneckAttnBlock>>,
    mid_res2: Arc<AdaGnResBlock>,
    up_levels: Vec<UpLevel>,
    out_norm: GroupNorm,
    out_film: FiLM,
    out_conv: Conv2d,
    reward_done_head: Option<RewardDoneHead>,
}

impl FlowWorldModel {
    /// Construct and validate a new [`FlowWorldModel`] (current [`crate::WORLD_FORMAT_SPEC`]) initialised
    /// deterministically from `rng`.
    pub fn new(config: WorldModelConfig, rng: &mut Rng) -> Result<Self> {
        Self::new_for_spec(config, crate::io::WORLD_FORMAT_SPEC, rng)
    }

    /// Construct and validate a [`FlowWorldModel`] matching `.folo` world format `format_spec` (`1`, `2`, or `3`).
    pub fn new_for_spec(config: WorldModelConfig, format_spec: u32, rng: &mut Rng) -> Result<Self> {
        config.validate()?;
        if !matches!(
            format_spec,
            crate::io::WORLD_FORMAT_SPEC_V1 | crate::io::WORLD_FORMAT_SPEC_V2 | crate::io::WORLD_FORMAT_SPEC
        ) {
            return Err(WorldError::Invalid(format!(
                "unsupported FlowWorldModel format spec {format_spec} (supported: 1, 2, {})",
                crate::io::WORLD_FORMAT_SPEC
            )));
        }
        let spec = config.scale.spec_for_format(format_spec);
        let ch = spec.channels;
        let groups = spec.groups;
        let cond_dim = spec.cond_dim;

        let in_conv = Conv2d::try_new(Conv2dConfig::new(config.in_channels(), ch[0], 3).padding(1), rng)?;
        let cond_embed = CondEmbed::new_with_spec(
            spec.time_dim,
            cond_dim,
            config.context_len,
            &config.action,
            format_spec,
            rng,
        )?;

        let mut down_levels = Vec::with_capacity(4);
        for level in 0..4 {
            let c = ch[level];
            let mut blocks = Vec::with_capacity(spec.blocks_per_level);
            for _ in 0..spec.blocks_per_level {
                blocks.push(Arc::new(AdaGnResBlock::new(c, c, cond_dim, groups, rng)?));
            }
            let downsample = if level < 3 {
                Some(Conv2d::try_new(Conv2dConfig::new(c, ch[level + 1], 3).stride(2).padding(1), rng)?)
            } else {
                None
            };
            down_levels.push(DownLevel { blocks, downsample });
        }

        let mid_c = ch[3];
        let mid_res1 = Arc::new(AdaGnResBlock::new(mid_c, mid_c, cond_dim, groups, rng)?);
        let spatial_memory = if config.memory_channels > 0 {
            Some(BottleneckMemory::new(config.memory_kind, mid_c, config.memory_channels, rng)?)
        } else {
            None
        };
        let head_dim = mid_c / spec.attn_heads;
        let rope2d = Arc::new(RoPE2d::new(head_dim, config.max_grid_hw, config.max_grid_hw)?);
        let mut mid_attn = Vec::with_capacity(spec.attn_layers);
        for _ in 0..spec.attn_layers {
            mid_attn.push(Arc::new(BottleneckAttnBlock::new(mid_c, spec.attn_heads, groups, rng)?));
        }
        let mid_res2 = Arc::new(AdaGnResBlock::new(mid_c, mid_c, cond_dim, groups, rng)?);

        let mut up_levels = Vec::with_capacity(4);
        for level in (0..4).rev() {
            let c = ch[level];
            let mut blocks = Vec::with_capacity(spec.blocks_per_level);
            // First block receives concatenated `[decoder_feat, skip_feat]` with `2 * c` channels.
            blocks.push(Arc::new(AdaGnResBlock::new(2 * c, c, cond_dim, groups, rng)?));
            for _ in 1..spec.blocks_per_level {
                blocks.push(Arc::new(AdaGnResBlock::new(c, c, cond_dim, groups, rng)?));
            }
            let upsample = if level > 0 { Some(UpStage::new(c, ch[level - 1], rng)?) } else { None };
            up_levels.push(UpLevel { blocks, upsample });
        }

        let c_z = config.latent_channels;
        let out_norm = GroupNorm::new(groups.min(ch[0]), ch[0])?;
        let out_film = FiLM::new(cond_dim, ch[0])?;
        // Zero-initialise output projection so initial residual `delta = 0` (`x1_hat = (1 - tau) * c_last`).
        let out_conv = zero_conv2d(Conv2dConfig::new(ch[0], c_z, 3).padding(1))?;

        let reward_done_head = if config.predict_reward_done {
            Some(RewardDoneHead::new_for_spec(mid_c, ch[0], cond_dim, format_spec, rng)?)
        } else {
            None
        };

        Ok(Self {
            config,
            format_spec,
            in_conv,
            cond_embed,
            down_levels,
            mid_res1,
            spatial_memory,
            rope2d,
            mid_attn,
            mid_res2,
            up_levels,
            out_norm,
            out_film,
            out_conv,
            reward_done_head,
        })
    }

    /// `.folo` world format spec revision this model instance was constructed for (`1`, `2`, or `3`).
    pub const fn format_spec(&self) -> u32 {
        self.format_spec
    }

    /// Enable or disable activation checkpointing for subsequent training forwards.
    pub fn set_grad_checkpoint(&mut self, on: bool) {
        self.config.grad_checkpoint = on;
    }

    /// Create a new independent [`FlowWorldModel`] with the same config, device, and dtype as `self`,
    /// freshly initialised from `seed` (useful for EMA shadow allocation before copying tensors).
    pub fn clone_structure(&self, seed: u64) -> Result<Self> {
        let mut copy = Self::new_for_spec(self.config.clone(), self.format_spec, &mut Rng::seed(seed))?;
        move_module_to(&mut copy, self.weight_dtype(), self.device())?;
        Ok(copy)
    }
}

impl Module for FlowWorldModel {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("in_conv", &self.in_conv);
        f("cond_embed", &self.cond_embed);
        for (i, lvl) in self.down_levels.iter().enumerate() {
            f(&format!("down.{i}"), lvl);
        }
        f("mid.res1", self.mid_res1.as_ref());
        if let Some(mem) = &self.spatial_memory {
            f("mid.memory", mem);
        }
        f("mid.rope2d", self.rope2d.as_ref());
        for (i, attn) in self.mid_attn.iter().enumerate() {
            f(&format!("mid.attn.{i}"), attn.as_ref());
        }
        f("mid.res2", self.mid_res2.as_ref());
        for (i, lvl) in self.up_levels.iter().enumerate() {
            f(&format!("up.{i}"), lvl);
        }
        f("out_norm", &self.out_norm);
        f("out_film", &self.out_film);
        f("out_conv", &self.out_conv);
        if let Some(head) = &self.reward_done_head {
            f("reward_done_head", head);
        }
    }
}

impl WorldModel for FlowWorldModel {
    fn config(&self) -> &WorldModelConfig {
        &self.config
    }

    fn supports_action_history(&self) -> bool {
        self.format_spec >= crate::io::WORLD_FORMAT_SPEC_V2
    }

    fn memory_shape(&self, batch: usize, latent_hw: [usize; 2]) -> Option<[usize; 4]> {
        self.spatial_memory.as_ref().map(|cell| cell.state_shape(batch, latent_hw[0] / 8, latent_hw[1] / 8))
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
        Some(super::NativeSampler::Unet(self))
    }
}

impl FlowWorldModel {
    pub(super) fn forward_velocity(&self, mut req: VelocityRequest<'_>) -> Result<VelocityOutput> {
        let VelocityRequest { x_t, context, memory, .. } = req;
        let c_z = self.config.latent_channels;
        let (b, h, w) = validate_xt_and_context(
            x_t,
            context,
            c_z,
            self.config.context_channels(),
            8,
            "8",
            self.spatial_memory.is_none() && memory.is_some(),
            "FlowWorldModel",
        )?;

        let ckpt = self.config.grad_checkpoint;
        let cond = req.condition(&self.cond_embed, b)?;

        let mut feat = req.stem(&self.in_conv, Ok)?;

        let mut skips = Vec::with_capacity(4);
        for lvl in &self.down_levels {
            for blk in &lvl.blocks {
                feat = run_res_block(&mut req, blk, &feat, &cond, ckpt)?;
            }
            skips.push(feat.clone());
            if let Some(ds) = &lvl.downsample {
                feat = ds.forward(&feat)?;
            }
        }

        let mid1 = run_res_block(&mut req, &self.mid_res1, &feat, &cond, ckpt)?;
        let (mid1, memory_out) = match &self.spatial_memory {
            Some(cell) => {
                let h_in = prepare_spatial_memory_input(
                    memory,
                    cell.state_shape(b, h / 8, w / 8),
                    cell.init_dtype(mid1.dtype()),
                    mid1.device(),
                    "FlowWorldModel",
                )?;
                let (fused, h_next) = req.memory_step(cell, &mid1, &h_in)?;
                (fused, Some(h_next))
            }
            None => (mid1, None),
        };

        feat = mid1.clone();
        for attn in &self.mid_attn {
            feat = run_attn_block(attn, &self.rope2d, &feat, ckpt)?;
        }
        feat = run_res_block(&mut req, &self.mid_res2, &feat, &cond, ckpt)?;

        for lvl in &self.up_levels {
            let skip = skips.pop().expect("balanced encoder/decoder skip stack");
            let skip_cast = match_dtype(&skip, feat.dtype())?;
            feat = Tensor::cat(&[feat, skip_cast], 1)?;
            for blk in &lvl.blocks {
                feat = run_res_block(&mut req, blk, &feat, &cond, ckpt)?;
            }
            if let Some(us) = &lvl.upsample {
                feat = us.forward(&feat)?;
            }
        }

        let (scale, shift) = req.film(&self.out_film, &cond)?;
        let feat =
            fused_ops::group_norm_film_act(&self.out_norm, &feat, Some(&scale), Some(&shift), NormAct::Gelu)?;
        let (reward, done_logits) = match self.reward_done_head.as_ref().filter(|_| req.need_heads) {
            Some(head) => req.heads(|start| {
                let out_tap = (self.format_spec >= crate::io::WORLD_FORMAT_SPEC)
                    .then(|| feat.narrow(0, start, b))
                    .transpose()?;
                head.forward(&mid1.narrow(0, start, b)?, out_tap.as_ref(), &cond.narrow(0, start, b)?)
            })?,
            None => (None, None),
        };
        // The narrow output convolution also changes split-K reduction order at B=2.
        let delta = if req.paired() {
            Tensor::cat(
                &[
                    self.out_conv.forward(&feat.narrow(0, 0, 1)?)?,
                    self.out_conv.forward(&feat.narrow(0, 1, 1)?)?,
                ],
                0,
            )?
        } else {
            self.out_conv.forward(&feat)?
        };
        let velocity = req.velocity(&delta, self.config.context_len)?;
        Ok(VelocityOutput { velocity, reward, done_logits, memory_out })
    }
}

// Keep the decoder wiring aligned with the primitive, even on grids
// large enough to reach the paired coarse products.
#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn up_stage_uses_shared_projection_only_for_f32_inference() -> Result<()> {
        let mut rng = Rng::seed(2014);
        let stage = UpStage::new(64, 64, &mut rng)?;
        let x = Tensor::randn([1, 64, 16, 16], 0., 0.3, &mut rng);
        let w = &stage.conv.weight;
        let b = stage.conv.bias.as_ref();
        assert!(folo_core::cpu::try_project_up2x(&x, w, b)?.is_none());
        let direct = stage.forward(&x)?.to_vec::<f32>()?;
        assert_eq!(direct, x.conv2d_up2x(w, b)?.to_vec::<f32>()?);
        let _guard = folo_core::no_grad();
        let projection = folo_core::cpu::try_project_up2x(&x, w, b)?.expect("paired 16x16 grid");
        let inferred = stage.forward(&x)?.to_vec::<f32>()?;
        assert_eq!(inferred, projection.to_vec::<f32>()?);
        assert!(inferred.iter().zip(direct).all(|(p, q)| (p - q).abs() <= 2e-5 * (1. + q.abs())));
        Ok(())
    }
}

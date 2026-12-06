//! 4-level AdaGN + 2-D RoPE attention UNet implementing [`WorldModel`] (`FlowWorldModel`).

use std::sync::Arc;

use folo_core::rng::Rng;
use folo_core::{DType, NormAct, Tensor, is_grad_enabled};
use folo_nn::{Conv2d, Conv2dConfig, FiLM, Forward, GroupNorm, Module, RoPE2d, Upsample, checkpoint_module};

use super::blocks::{AdaGnResBlock, BottleneckAttnBlock, CondEmbed, RewardDoneHead};
use super::memory::SpatialMemoryCell;
use super::{VelocityOutput, WorldModel, match_dtype};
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
    up: Upsample,
    conv: Conv2d,
}

impl UpStage {
    fn new(in_ch: usize, out_ch: usize, rng: &mut Rng) -> Result<Self> {
        let conv = Conv2d::try_new(Conv2dConfig::new(in_ch, out_ch, 3).padding(1), rng)?;
        Ok(Self { up: Upsample::nearest(2), conv })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let up = self.up.forward(x)?;
        Ok(self.conv.forward(&up)?)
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

/// Helper module pairing a bottleneck attention block and its shared `RoPE2d` buffers for
/// [`checkpoint_module`] so storage versions of both weights and RoPE tables are tracked.
struct AttnCheckpointPair {
    block: Arc<BottleneckAttnBlock>,
    rope: Arc<RoPE2d>,
}

impl Module for AttnCheckpointPair {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("block", self.block.as_ref());
        f("rope", self.rope.as_ref());
    }
}

fn run_res_block(block: &Arc<AdaGnResBlock>, x: &Tensor, cond: &Tensor, ckpt: bool) -> Result<Tensor> {
    if ckpt && is_grad_enabled() {
        let b = Arc::clone(block);
        Ok(checkpoint_module(block.as_ref(), &[x, cond], move |xs| {
            b.forward(&xs[0], &xs[1]).map_err(world_to_nn_err)
        })?)
    } else {
        block.forward(x, cond)
    }
}

fn run_attn_block(
    block: &Arc<BottleneckAttnBlock>,
    rope: &Arc<RoPE2d>,
    x: &Tensor,
    ckpt: bool,
) -> Result<Tensor> {
    if ckpt && is_grad_enabled() {
        let pair = AttnCheckpointPair { block: Arc::clone(block), rope: Arc::clone(rope) };
        let b = Arc::clone(block);
        let r = Arc::clone(rope);
        Ok(checkpoint_module(&pair, &[x], move |xs| b.forward(&xs[0], r.as_ref()).map_err(world_to_nn_err))?)
    } else {
        block.forward(x, rope.as_ref())
    }
}

fn world_to_nn_err(e: WorldError) -> folo_nn::Error {
    match e {
        WorldError::Core(c) => folo_nn::Error::Core(c),
        WorldError::Nn(n) => n,
        other => folo_nn::Error::Invalid(other.to_string()),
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
    cond_embed: CondEmbed,
    down_levels: Vec<DownLevel>,
    mid_res1: Arc<AdaGnResBlock>,
    spatial_memory: Option<SpatialMemoryCell>,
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
            Some(SpatialMemoryCell::new(mid_c, config.memory_channels, rng)?)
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
        let out_conv = Conv2d::from_tensors(
            Conv2dConfig::new(ch[0], c_z, 3).padding(1),
            Tensor::zeros([c_z, ch[0], 3, 3]).requires_grad_(),
            Some(Tensor::zeros([c_z]).requires_grad_()),
        )?;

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
        if self.config.memory_channels == 0 {
            None
        } else {
            Some([batch, self.config.memory_channels, latent_hw[0] / 8, latent_hw[1] / 8])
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
        let c_z = self.config.latent_channels;
        let (b, cx, h, w) = x_t.dims4().map_err(|_| {
            WorldError::Invalid(format!("FlowWorldModel: x_t must be [B, {c_z}, H, W], got {:?}", x_t.dims()))
        })?;
        if cx != c_z {
            return Err(WorldError::Invalid(format!(
                "FlowWorldModel: x_t must have {c_z} channels, got {cx}"
            )));
        }
        if h < 8 || w < 8 || !h.is_multiple_of(8) || !w.is_multiple_of(8) {
            return Err(WorldError::Invalid(format!(
                "FlowWorldModel: spatial size {h}x{w} must be >= 8 and divisible by 8"
            )));
        }
        let expected_cc = self.config.context_channels();
        let (bc, cc, hc, wc) = context.dims4().map_err(|_| {
            WorldError::Invalid(format!(
                "FlowWorldModel: context must be [B, {expected_cc}, H, W], got {:?}",
                context.dims()
            ))
        })?;
        if (bc, cc, hc, wc) != (b, expected_cc, h, w) {
            return Err(WorldError::Invalid(format!(
                "FlowWorldModel: context shape [{bc}, {cc}, {hc}, {wc}] does not match expected [{b}, {expected_cc}, {h}, {w}]"
            )));
        }
        if self.spatial_memory.is_none() && memory.is_some() {
            return Err(WorldError::Invalid(
                "FlowWorldModel: received memory tensor for stateless model (memory_channels = 0)".into(),
            ));
        }

        let ckpt = self.config.grad_checkpoint;
        let cond = self.cond_embed.forward(t, tau, action, b)?;

        let ctx_cast = match_dtype(context, x_t.dtype())?;
        let inp = Tensor::cat(&[x_t.clone(), ctx_cast], 1)?;
        let mut feat = self.in_conv.forward(&inp)?;

        let mut skips = Vec::with_capacity(4);
        for lvl in &self.down_levels {
            for blk in &lvl.blocks {
                feat = run_res_block(blk, &feat, &cond, ckpt)?;
            }
            skips.push(feat.clone());
            if let Some(ds) = &lvl.downsample {
                feat = ds.forward(&feat)?;
            }
        }

        let mid1 = run_res_block(&self.mid_res1, &feat, &cond, ckpt)?;
        let (mid1, memory_out) = match &self.spatial_memory {
            Some(cell) => {
                let expected = [b, self.config.memory_channels, h / 8, w / 8];
                let h_in = match memory {
                    Some(h_prev) => {
                        if h_prev.dims() != expected {
                            return Err(WorldError::Invalid(format!(
                                "FlowWorldModel: memory shape {:?} does not match expected {expected:?}",
                                h_prev.dims()
                            )));
                        }
                        if h_prev.device() != mid1.device() {
                            return Err(WorldError::Invalid(format!(
                                "FlowWorldModel: memory device {:?} does not match model device {:?}",
                                h_prev.device(),
                                mid1.device()
                            )));
                        }
                        h_prev.clone()
                    }
                    None => Tensor::zeros_with(expected, mid1.dtype(), mid1.device())?,
                };
                let (fused, h_next) = cell.forward(&mid1, &h_in)?;
                (fused, Some(h_next))
            }
            None => (mid1, None),
        };

        feat = mid1.clone();
        for attn in &self.mid_attn {
            feat = run_attn_block(attn, &self.rope2d, &feat, ckpt)?;
        }
        feat = run_res_block(&self.mid_res2, &feat, &cond, ckpt)?;

        for lvl in &self.up_levels {
            let skip = skips.pop().expect("balanced encoder/decoder skip stack");
            let skip_cast = match_dtype(&skip, feat.dtype())?;
            feat = Tensor::cat(&[feat, skip_cast], 1)?;
            for blk in &lvl.blocks {
                feat = run_res_block(blk, &feat, &cond, ckpt)?;
            }
            if let Some(us) = &lvl.upsample {
                feat = us.forward(&feat)?;
            }
        }

        let (scale, shift) = self.out_film.project(&cond)?;
        let feat = self.out_norm.forward_film_act(&feat, Some(&scale), Some(&shift), NormAct::Gelu)?;
        let (reward, done_logits) = match &self.reward_done_head {
            Some(head) => {
                let out_tap = (self.format_spec >= crate::io::WORLD_FORMAT_SPEC).then_some(&feat);
                let (r, d) = head.forward(&mid1, out_tap, &cond)?;
                (Some(r), Some(d))
            }
            None => (None, None),
        };
        let delta = self.out_conv.forward(&feat)?;

        // Rectified-Flow x1-residual parameterization (JiT / DIAMOND-style pixel skip):
        //   x1_hat = (1 - tau) * c_last + delta,   v = (x1_hat - x_t) / max(1 - t, 0.05)
        // With zero-init `out_conv`, initial trajectories flow directly to `c_last`, and `delta`
        // only has to model the noise-free physical frame change `x1 - c_last`.
        let out_dt = delta.dtype();
        let c_last = context.narrow(1, c_z * (self.config.context_len - 1), c_z)?;
        let c_last = match_dtype(&c_last, out_dt)?;
        let x_t_c = match_dtype(x_t, out_dt)?;
        let keep_ctx = match_dtype(&tau.reshape([b, 1, 1, 1])?.rsub_scalar(1.0)?, out_dt)?;
        let x1_hat = c_last.mul(&keep_ctx)?.add(&delta)?;
        let denom = match_dtype(&t.reshape([b, 1, 1, 1])?.rsub_scalar(1.0)?.maximum_scalar(0.05)?, out_dt)?;
        let velocity = x1_hat.sub(&x_t_c)?.div(&denom)?;
        Ok(VelocityOutput { velocity, reward, done_logits, memory_out })
    }
}

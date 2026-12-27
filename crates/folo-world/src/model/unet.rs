//! 4-level AdaGN + 2-D RoPE attention UNet implementing [`WorldModel`] (`FlowWorldModel`).

use std::sync::Arc;

use folo_core::rng::Rng;
use folo_core::{DType, NormAct, Tensor, is_grad_enabled};
use folo_nn::{Conv2d, Conv2dConfig, FiLM, Forward, GroupNorm, Module, RoPE2d, checkpoint_module};

use super::blocks::{AdaGnResBlock, BottleneckAttnBlock, CondEmbed, RewardDoneHead};
use super::{
    BottleneckMemory, VelocityOutput, VelocityRequest, WorldModel, checkpoint_block_rope, fused_ops,
    match_dtype_into, step_bottleneck_memory, validate_xt_and_context, world_to_nn_err, zero_conv2d,
};
use crate::codec::clone_module_structure;
use crate::config::WorldModelConfig;
use crate::error::Result;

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
    x: Tensor,
    cond: &Tensor,
    ckpt: bool,
) -> Result<Tensor> {
    if ckpt && is_grad_enabled() {
        let b = Arc::clone(block);
        Ok(checkpoint_module(block.as_ref(), &[&x, cond], move |xs| {
            b.forward(&xs[0], &xs[1]).map_err(world_to_nn_err)
        })?)
    } else {
        block.forward_with_film_owned(x, || req.film(&block.film, cond))
    }
}

fn run_attn_block(
    block: &Arc<BottleneckAttnBlock>,
    rope: &Arc<RoPE2d>,
    x: &Tensor,
    ckpt: bool,
) -> Result<Tensor> {
    if ckpt && is_grad_enabled() {
        checkpoint_block_rope(block, rope, &[x], |b, r, xs| b.forward(&xs[0], r))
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
        invalid_if!(
            !matches!(
                format_spec,
                crate::io::WORLD_FORMAT_SPEC_V1
                    | crate::io::WORLD_FORMAT_SPEC_V2
                    | crate::io::WORLD_FORMAT_SPEC
            ),
            "unsupported FlowWorldModel format spec {format_spec} (supported: 1, 2, {})",
            crate::io::WORLD_FORMAT_SPEC
        );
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
        clone_module_structure(
            || Self::new_for_spec(self.config.clone(), self.format_spec, &mut Rng::seed(seed)),
            self.weight_dtype(),
            self.device(),
        )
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
                feat = run_res_block(&mut req, blk, feat, &cond, ckpt)?;
            }
            skips.push(feat.clone());
            if let Some(ds) = &lvl.downsample {
                feat = ds.forward(&feat)?;
            }
        }

        let need_head = self.reward_done_head.is_some() && req.need_heads;
        let mut mid1 = run_res_block(&mut req, &self.mid_res1, feat, &cond, ckpt)?;
        let memory_out = match &self.spatial_memory {
            Some(cell) => {
                let (fused, h_next) =
                    step_bottleneck_memory(cell, &req, &mid1, memory, b, [h / 8, w / 8], "FlowWorldModel")?;
                mid1 = fused;
                Some(h_next)
            }
            None => None,
        };

        let (mut feat, head_mid1) = if need_head { (mid1.clone(), Some(mid1)) } else { (mid1, None) };
        for attn in &self.mid_attn {
            feat = run_attn_block(attn, &self.rope2d, &feat, ckpt)?;
        }
        feat = run_res_block(&mut req, &self.mid_res2, feat, &cond, ckpt)?;

        for lvl in &self.up_levels {
            let skip =
                match_dtype_into(skips.pop().expect("balanced encoder/decoder skip stack"), feat.dtype())?;
            feat = Tensor::cat(&[feat, skip], 1)?;
            for blk in &lvl.blocks {
                feat = run_res_block(&mut req, blk, feat, &cond, ckpt)?;
            }
            if let Some(us) = &lvl.upsample {
                feat = us.forward(&feat)?;
            }
        }
        drop(skips);

        {
            let (scale, shift) = req.film(&self.out_film, &cond)?;
            feat = fused_ops::group_norm_film_act(
                &self.out_norm,
                &feat,
                Some(&scale),
                Some(&shift),
                NormAct::Gelu,
            )?;
        }
        let (reward, done_logits) = match self.reward_done_head.as_ref().filter(|_| req.need_heads) {
            Some(head) => {
                let mid = head_mid1.as_ref().expect("head_mid1 retained when need_head is true");
                req.heads(|start| {
                    let out_tap = (self.format_spec >= crate::io::WORLD_FORMAT_SPEC)
                        .then(|| feat.narrow(0, start, b))
                        .transpose()?;
                    head.forward(&mid.narrow(0, start, b)?, out_tap.as_ref(), &cond.narrow(0, start, b)?)
                })?
            }
            None => (None, None),
        };
        drop((head_mid1, cond));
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
        drop(feat);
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

    #[test]
    fn adagn_owned_matches_borrowed_bit_identically_and_preserves_gradients() -> Result<()> {
        let mut rng = Rng::seed(2027);
        let bits = |t: &Tensor| t.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>();
        for (in_ch, out_ch) in [(8usize, 8usize), (16, 8)] {
            let blk = AdaGnResBlock::new(in_ch, out_ch, 16, 4, &mut rng)?;
            {
                let _ng = folo_core::no_grad();
                for (_, p) in blk.film.named_parameters() {
                    p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.2, &mut rng))?;
                }
            }
            let x = Tensor::randn([2, in_ch, 8, 8], 0.0, 0.5, &mut rng);
            let cond = Tensor::randn([2, 16], 0.0, 0.5, &mut rng);
            {
                let _ng = folo_core::no_grad();
                let borrowed = folo_core::cpu::in_pool(|| blk.forward(&x, &cond))?;
                let owned = folo_core::cpu::in_pool(|| blk.forward_owned(x.clone(), &cond))?;
                assert_eq!(bits(&borrowed), bits(&owned), "no_grad mismatch for {in_ch}->{out_ch}");
            }
            let w = Tensor::randn([2, out_ch, 8, 8], 0.0, 0.3, &mut rng);
            let (xb, cb) = (x.detach().requires_grad_(), cond.detach().requires_grad_());
            let yb = blk.forward(&xb, &cb)?;
            let gb = yb.mul(&w)?.mean_all()?.backward()?;
            let (xo, co) = (x.detach().requires_grad_(), cond.detach().requires_grad_());
            let yo = blk.forward_owned(xo.clone(), &co)?;
            let go = yo.mul(&w)?.mean_all()?.backward()?;
            assert_eq!(bits(&yb), bits(&yo), "grad forward mismatch for {in_ch}->{out_ch}");
            for (got, want, label) in [
                (go.get(&xo).unwrap(), gb.get(&xb).unwrap(), "dx"),
                (go.get(&co).unwrap(), gb.get(&cb).unwrap(), "dcond"),
            ] {
                for (a, b) in got.to_vec::<f32>()?.into_iter().zip(want.to_vec::<f32>()?) {
                    assert!((a - b).abs() <= 1e-6, "{in_ch}->{out_ch} {label}: {a} vs {b}");
                }
            }
            for (name, p) in blk.named_parameters() {
                let (ga, gb) = (go.get(&p).unwrap().to_vec::<f32>()?, gb.get(&p).unwrap().to_vec::<f32>()?);
                for (a, b) in ga.into_iter().zip(gb) {
                    assert!((a - b).abs() <= 1e-6, "{in_ch}->{out_ch} {name}: {a} vs {b}");
                }
            }
        }
        Ok(())
    }

    #[test]
    fn flow_world_buffer_reuse_preserves_live_outputs_and_backward() -> Result<()> {
        use crate::config::{MemoryKind, WorldActionConfig, WorldScale};

        let bits = |t: &Tensor| t.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>();
        for (mem_ch, mem_kind, with_rd) in [
            (0usize, MemoryKind::ConvGru, false),
            (8, MemoryKind::ConvGru, true),
            (8, MemoryKind::DeltaNet, true),
        ] {
            let mut rng = Rng::seed(3100 + mem_ch as u64 + u64::from(with_rd));
            let cfg = WorldModelConfig::new(
                WorldScale::TinyTest,
                [8, 8],
                2,
                WorldActionConfig::Discrete { num_actions: 3 },
            )
            .with_memory_channels(mem_ch)
            .with_memory_kind(mem_kind)
            .with_reward_done(with_rd);
            let mut model = FlowWorldModel::new(cfg, &mut rng)?;
            {
                let _ng = folo_core::no_grad();
                model.out_conv.weight.copy_from(&Tensor::randn(
                    model.out_conv.weight.dims(),
                    0.0,
                    0.05,
                    &mut rng,
                ))?;
            }
            let x1 = Tensor::randn([1, 3, 8, 8], 0.0, 0.5, &mut rng);
            let ctx1 = Tensor::randn([1, 6, 8, 8], 0.0, 0.5, &mut rng);
            let t = Tensor::from_slice(&[0.3f32], [1])?;
            let tau = Tensor::zeros([1]);
            let act = Tensor::from_slice(&[0u32, 1], [1, 2])?;
            let mem1 = model.memory_shape(1, [8, 8]).map(|s| Tensor::randn(s, 0.0, 0.2, &mut rng));

            // 1. Grad vs no_grad bit-exactness on 8x8 (direct convs) + live-output isolation across
            //    a second pooled inference pass with different inputs.
            let out_grad = model.predict_velocity_with_memory(&x1, &ctx1, &t, &tau, &act, mem1.as_ref())?;
            let (out_ng, v_bits, r_bits, d_bits, m_bits) = {
                let _ng = folo_core::no_grad();
                let out = folo_core::cpu::in_pool(|| {
                    model.predict_velocity_with_memory(&x1, &ctx1, &t, &tau, &act, mem1.as_ref())
                })?;
                let vb = bits(&out.velocity);
                let rb = out.reward.as_ref().map(bits);
                let db = out.done_logits.as_ref().map(bits);
                let mb = out.memory_out.as_ref().map(bits);
                assert_eq!(vb, bits(&out_grad.velocity));
                assert_eq!(rb, out_grad.reward.as_ref().map(bits));
                assert_eq!(db, out_grad.done_logits.as_ref().map(bits));
                assert_eq!(mb, out_grad.memory_out.as_ref().map(bits));
                // Second pooled forward must not clobber retained outputs from the first call.
                let x2 = Tensor::randn([1, 3, 8, 8], 0.0, 0.5, &mut rng);
                let ctx2 = Tensor::randn([1, 6, 8, 8], 0.0, 0.5, &mut rng);
                let _ = folo_core::cpu::in_pool(|| {
                    model.predict_velocity_with_memory(&x2, &ctx2, &t, &tau, &act, mem1.as_ref())
                })?;
                (out, vb, rb, db, mb)
            };
            assert_eq!(bits(&out_ng.velocity), v_bits);
            assert_eq!(out_ng.reward.as_ref().map(bits), r_bits);
            assert_eq!(out_ng.done_logits.as_ref().map(bits), d_bits);
            assert_eq!(out_ng.memory_out.as_ref().map(bits), m_bits);

            // 2. Autograd backward + checkpoint parity.
            let x_leaf = x1.detach().requires_grad_();
            let o1 = model.predict_velocity_with_memory(&x_leaf, &ctx1, &t, &tau, &act, mem1.as_ref())?;
            let mut loss = o1.velocity.square()?.mean_all()?;
            if let Some(r) = &o1.reward {
                loss = loss.add(&r.square()?.mean_all()?)?;
            }
            if let Some(m) = &o1.memory_out {
                loss = loss.add(&m.square()?.mean_all()?)?;
            }
            let g1 = loss.backward()?;
            let dx1 = g1.get(&x_leaf).unwrap().to_vec::<f32>()?;
            assert!(dx1.iter().all(|v| v.is_finite()) && dx1.iter().any(|&v| v.abs() > 1e-6));

            model.set_grad_checkpoint(true);
            let x_ckpt = x1.detach().requires_grad_();
            let o2 = model.predict_velocity_with_memory(&x_ckpt, &ctx1, &t, &tau, &act, mem1.as_ref())?;
            let mut loss2 = o2.velocity.square()?.mean_all()?;
            if let Some(r) = &o2.reward {
                loss2 = loss2.add(&r.square()?.mean_all()?)?;
            }
            if let Some(m) = &o2.memory_out {
                loss2 = loss2.add(&m.square()?.mean_all()?)?;
            }
            let g2 = loss2.backward()?;
            let dx2 = g2.get(&x_ckpt).unwrap().to_vec::<f32>()?;
            for (a, b) in dx1.iter().zip(&dx2) {
                assert!((a - b).abs() <= 1e-5, "grad_checkpoint dx mismatch: {a} vs {b}");
            }
        }
        Ok(())
    }
}

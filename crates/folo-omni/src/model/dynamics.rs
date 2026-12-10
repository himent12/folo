//! 4-level AdaGN + 2-D RoPE Rectified Flow dynamics UNet ([`OmniDynamicsCore`]) and
//! object-grounded multi-scale symlog reward & done head ([`OmniRewardDoneHead`]).

mod ode_hoist;

use std::sync::Arc;

use folo_core::rng::Rng;
use folo_core::{NormAct, Tensor};
use folo_nn::{Conv2d, Conv2dConfig, FiLM, Forward, GroupNorm, Linear, Module, RoPE2d, Upsample};
use folo_world::{AdaGnResBlock, BottleneckAttnBlock, CondEmbed, SpatialMemoryCell};

pub(crate) use ode_hoist::PreparedOdeCond;
use ode_hoist::{add_broadcast_cfg, tight_leading_batch};

use super::ops::{match_dtype, run_adagn_res_block, run_attn_block, safe_groups, spatial_max_safe};
use crate::config::OmniModelConfig;
use crate::error::{OmniError, Result};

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

/// Multi-scale symlog reward and 2-class termination (`done`) head tapping `mid.res1`,
/// full-resolution decoder output `out_feat`, `cond`, and optional object-grounded
/// `[GAP(s3), GMP(s3), GAP(|delta_n3|)]` features.
///
/// Separate contiguous `reward_out` and `done_out` linear heads preserve `ForwardPlans::run_many`
/// compatibility.
pub struct OmniRewardDoneHead {
    /// Hidden fusion projection -> `cond_dim`.
    pub fc1: Linear,
    /// Scalar symlog reward projection `Linear(cond_dim -> 1)`.
    pub reward_out: Linear,
    /// 2-class termination logits `Linear(cond_dim -> 2)` (`[running, done]`).
    pub done_out: Linear,
    object_grounded: bool,
}

/// Object-grounding input accepted by [`OmniRewardDoneHead::forward_with_grounding`]: either raw
/// spatial `(s3, delta_n3)` maps or pre-pooled `cat[GAP(s3), GMP(s3), GAP(|delta_n3|)]`.
#[derive(Clone, Copy)]
pub(crate) enum ObjGrounding<'a> {
    Raw(&'a Tensor, &'a Tensor),
    Pooled(&'a Tensor),
}

impl OmniRewardDoneHead {
    /// Construct an [`OmniRewardDoneHead`]. When `object_grounded` is true, expects
    /// `(s3 [B, nc, H/8, W/8], delta_n3 [B, neck_c3, H/8, W/8])` alongside `(mid_feat, out_feat, cond)`.
    pub fn new(
        mid_dim: usize,
        out_dim: usize,
        cond_dim: usize,
        num_classes: usize,
        neck_c3: usize,
        object_grounded: bool,
        rng: &mut Rng,
    ) -> Result<Self> {
        if mid_dim == 0 || out_dim == 0 || cond_dim == 0 {
            return Err(OmniError::Invalid(format!(
                "OmniRewardDoneHead: mid_dim ({mid_dim}), out_dim ({out_dim}), cond_dim ({cond_dim}) must be > 0"
            )));
        }
        let extra_obj = if object_grounded { 2 * num_classes + neck_c3 } else { 0 };
        let in_dim = 2 * mid_dim + 2 * out_dim + cond_dim + extra_obj;
        let fc1 = Linear::new(in_dim, cond_dim, true, rng);
        let reward_out = Linear::new(cond_dim, 1, true, rng);
        let done_out = Linear::new(cond_dim, 2, true, rng);
        Ok(Self { fc1, reward_out, done_out, object_grounded })
    }

    /// Predict `(reward_symlog [B, 1], done_logits [B, 2])`.
    pub fn forward(
        &self,
        mid_feat: &Tensor,
        out_feat: &Tensor,
        cond: &Tensor,
        obj_grounding: Option<(&Tensor, &Tensor)>,
    ) -> Result<(Tensor, Tensor)> {
        self.forward_with_grounding(
            mid_feat,
            out_feat,
            cond,
            obj_grounding.map(|(s3, dn3)| ObjGrounding::Raw(s3, dn3)),
        )
    }

    pub(crate) fn forward_with_grounding(
        &self,
        mid_feat: &Tensor,
        out_feat: &Tensor,
        cond: &Tensor,
        obj_grounding: Option<ObjGrounding<'_>>,
    ) -> Result<(Tensor, Tensor)> {
        let mid_mean = mid_feat.mean([2, 3], false)?;
        let dt = mid_mean.dtype();
        let mid_max = spatial_max_safe(mid_feat, dt)?;
        let out_mean = match_dtype(&out_feat.mean([2, 3], false)?, dt)?;
        let out_max = spatial_max_safe(out_feat, dt)?;
        let cond_c = match_dtype(cond, dt)?;

        let joined = if self.object_grounded {
            match obj_grounding.ok_or_else(|| {
                OmniError::Invalid(
                    "OmniRewardDoneHead: object-grounded head requires (s3, delta_n3) context".into(),
                )
            })? {
                ObjGrounding::Raw(s3, delta_n3) => {
                    let s3_mean = match_dtype(&s3.mean([2, 3], false)?, dt)?;
                    let s3_max = spatial_max_safe(s3, dt)?;
                    let dn3_abs_mean = match_dtype(&delta_n3.abs()?.mean([2, 3], false)?, dt)?;
                    Tensor::cat(
                        &[mid_mean, mid_max, out_mean, out_max, cond_c, s3_mean, s3_max, dn3_abs_mean],
                        1,
                    )?
                }
                ObjGrounding::Pooled(pooled) => {
                    let g = match_dtype(pooled, dt)?;
                    Tensor::cat(&[mid_mean, mid_max, out_mean, out_max, cond_c, g], 1)?
                }
            }
        } else {
            Tensor::cat(&[mid_mean, mid_max, out_mean, out_max, cond_c], 1)?
        };

        let h = self.fc1.forward(&joined)?.gelu()?;
        let reward = self.reward_out.forward(&h)?;
        let done_logits = self.done_out.forward(&h)?;
        Ok((reward, done_logits))
    }
}

impl Module for OmniRewardDoneHead {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("fc1", &self.fc1);
        f("reward_out", &self.reward_out);
        f("done_out", &self.done_out);
    }
}

/// Internal encoder + bottleneck output shared by full [`OmniDynamicsCore::forward`],
/// decoder-skipping [`OmniDynamicsCore::forward_bottleneck`], and subset-decoded temporal prior
/// passes.
pub(crate) struct EncoderMidOutput {
    pub(crate) d3: Tensor,
    pub(crate) cond_eff: Tensor,
    pub(crate) mid1: Tensor,
    pub(crate) memory_out: Option<Tensor>,
    pub(crate) skips: Vec<Tensor>,
}

/// Internal output returned by [`OmniDynamicsCore::forward`], including post-`mid_res2` feature `d3`
/// and effective conditioning `cond_eff` for [`super::bridge::FuturePyramidAdapter`].
pub(crate) struct DynamicsOutput {
    pub velocity: Tensor,
    pub reward: Option<Tensor>,
    pub done_logits: Option<Tensor>,
    pub memory_out: Option<Tensor>,
    pub d3: Tensor,
    pub cond_eff: Tensor,
}

/// 4-level AdaGN Rectified Flow dynamics UNet (`H, H/2, H/4, H/8`) with:
/// - [`folo_world::CondEmbed`] (`t`, `tau`, `context_len`-step action history, zero GPU uploads),
/// - optional [`folo_world::SpatialMemoryCell`] recurrent ConvGRU at `H/8`,
/// - zero-init Vision → World [`super::bridge::ObjectPriorInjector`] injection at `H/8` and `cond`,
/// - [`folo_world::BottleneckAttnBlock`] with QK-RMSNorm + `RoPE2d`,
/// - zero-init residual `out_conv` (`x1_hat = (1 - tau) * c_last + delta`),
/// - optional object-grounded [`OmniRewardDoneHead`].
pub struct OmniDynamicsCore {
    latent_channels: usize,
    context_len: usize,
    memory_channels: usize,
    grad_checkpoint: bool,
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
    reward_done_head: Option<OmniRewardDoneHead>,
}

impl OmniDynamicsCore {
    /// Construct an [`OmniDynamicsCore`] matching `config`.
    pub fn new(config: &OmniModelConfig, rng: &mut Rng) -> Result<Self> {
        let spec = config.scale.spec();
        let ch = spec.dynamics;
        let groups = spec.groups;
        let cond_dim = spec.cond_dim;

        let in_conv =
            Conv2d::try_new(Conv2dConfig::new(config.dynamics_in_channels(), ch[0], 3).padding(1), rng)?;
        let cond_embed = CondEmbed::new(spec.time_dim, cond_dim, config.context_len, &config.action, rng)?;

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
            blocks.push(Arc::new(AdaGnResBlock::new(2 * c, c, cond_dim, groups, rng)?));
            for _ in 1..spec.blocks_per_level {
                blocks.push(Arc::new(AdaGnResBlock::new(c, c, cond_dim, groups, rng)?));
            }
            let upsample = if level > 0 { Some(UpStage::new(c, ch[level - 1], rng)?) } else { None };
            up_levels.push(UpLevel { blocks, upsample });
        }

        let c_z = config.latent_channels;
        let out_norm = GroupNorm::new(safe_groups(groups, ch[0]), ch[0])?;
        let out_film = FiLM::new(cond_dim, ch[0])?;
        // Zero-initialise output projection so initial residual `delta = 0` (`x1_hat = (1 - tau) * c_last`).
        let out_conv = Conv2d::from_tensors(
            Conv2dConfig::new(ch[0], c_z, 3).padding(1),
            Tensor::zeros([c_z, ch[0], 3, 3]).requires_grad_(),
            Some(Tensor::zeros([c_z]).requires_grad_()),
        )?;

        let reward_done_head = if config.predict_reward_done {
            Some(OmniRewardDoneHead::new(
                mid_c,
                ch[0],
                cond_dim,
                config.num_classes,
                spec.neck[0],
                config.object_prior,
                rng,
            )?)
        } else {
            None
        };

        Ok(Self {
            latent_channels: c_z,
            context_len: config.context_len,
            memory_channels: config.memory_channels,
            grad_checkpoint: config.grad_checkpoint,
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

    /// Enable or disable activation checkpointing across residual & attention blocks.
    pub fn set_grad_checkpoint(&mut self, on: bool) {
        self.grad_checkpoint = on;
    }

    /// Whether [`OmniRewardDoneHead`] is active on this dynamics core.
    #[inline]
    pub(crate) fn has_reward_done(&self) -> bool {
        self.reward_done_head.is_some()
    }

    /// Run only the dynamics encoder + bottleneck (`in_conv`, `down_levels`, `mid_res1`, optional
    /// `spatial_memory`, `mid_attn`, `mid_res2`), returning `(d3, cond_eff)` without allocating
    /// skip-connection stacks or running the UNet upsampling decoder, output conv, or reward/done head.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_bottleneck(
        &self,
        x_t: &Tensor,
        context: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        action: &Tensor,
        memory: Option<&Tensor>,
        prior_spatial: Option<&Tensor>,
        prior_cond: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        let enc = self.forward_encoder_mid(
            x_t,
            context,
            t,
            tau,
            action,
            memory,
            prior_spatial,
            prior_cond,
            false,
            true,
        )?;
        Ok((enc.d3, enc.cond_eff))
    }

    /// Decoder-skipping encoder + bottleneck pass returning `(d3, cond_eff, memory_out)` without
    /// allocating skip stacks or running the UNet decoder, `out_conv`, or reward/done head.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_bottleneck_with_memory(
        &self,
        x_t: &Tensor,
        context: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        action: &Tensor,
        memory: Option<&Tensor>,
        prior_spatial: Option<&Tensor>,
        prior_cond: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor, Option<Tensor>)> {
        let enc = self.forward_encoder_mid(
            x_t,
            context,
            t,
            tau,
            action,
            memory,
            prior_spatial,
            prior_cond,
            false,
            true,
        )?;
        Ok((enc.d3, enc.cond_eff, enc.memory_out))
    }

    /// Memory-only encoder + `SpatialMemoryCell` pass returning `memory_out` without running
    /// `prior_spatial`, bottleneck self-attention (`mid_attn`), `mid_res2`, or the UNet decoder.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_memory_only(
        &self,
        x_t: &Tensor,
        context: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        action: &Tensor,
        memory: Option<&Tensor>,
        prior_cond: Option<&Tensor>,
    ) -> Result<Option<Tensor>> {
        let enc =
            self.forward_encoder_mid(x_t, context, t, tau, action, memory, None, prior_cond, false, false)?;
        Ok(enc.memory_out)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_encoder_mid(
        &self,
        x_t: &Tensor,
        context: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        action: &Tensor,
        memory: Option<&Tensor>,
        prior_spatial: Option<&Tensor>,
        prior_cond: Option<&Tensor>,
        collect_skips: bool,
        need_post_memory: bool,
    ) -> Result<EncoderMidOutput> {
        let c_z = self.latent_channels;
        let (b, cx, h, w) = x_t.dims4().map_err(|_| {
            OmniError::Invalid(format!(
                "OmniDynamicsCore: x_t must be [B, {c_z}, H, W], got {:?}",
                x_t.dims()
            ))
        })?;
        if cx != c_z {
            return Err(OmniError::Invalid(format!(
                "OmniDynamicsCore: x_t must have {c_z} channels, got {cx}"
            )));
        }
        if h < 8 || w < 8 || !h.is_multiple_of(8) || !w.is_multiple_of(8) {
            return Err(OmniError::Invalid(format!(
                "OmniDynamicsCore: spatial size {h}x{w} must be >= 8 and divisible by 8"
            )));
        }
        let expected_cc = c_z * self.context_len;
        let (bc, cc, hc, wc) = context.dims4().map_err(|_| {
            OmniError::Invalid(format!(
                "OmniDynamicsCore: context must be [B, {expected_cc}, H, W], got {:?}",
                context.dims()
            ))
        })?;
        if (bc, cc, hc, wc) != (b, expected_cc, h, w) {
            return Err(OmniError::Invalid(format!(
                "OmniDynamicsCore: context shape [{bc}, {cc}, {hc}, {wc}] does not match expected [{b}, {expected_cc}, {h}, {w}]"
            )));
        }
        if self.spatial_memory.is_none() && memory.is_some() {
            return Err(OmniError::Invalid(
                "OmniDynamicsCore: received memory tensor for stateless model (memory_channels = 0)".into(),
            ));
        }

        let base_cond = self.cond_embed.forward(t, tau, action, b)?;
        let cond_eff = match prior_cond {
            Some(pc) => {
                if pc.dims() != base_cond.dims() {
                    return Err(OmniError::Invalid(format!(
                        "OmniDynamicsCore: prior_cond shape {:?} does not match conditioning {:?}",
                        pc.dims(),
                        base_cond.dims()
                    )));
                }
                base_cond.add(&match_dtype(pc, base_cond.dtype())?)?
            }
            None => base_cond,
        };

        let ctx_cast = match_dtype(context, x_t.dtype())?;
        let inp = Tensor::cat(&[x_t.clone(), ctx_cast], 1)?;
        let feat = self.in_conv.forward(&inp)?;

        self.forward_trunk(
            feat,
            cond_eff,
            b,
            h,
            w,
            memory,
            prior_spatial,
            false,
            collect_skips,
            need_post_memory,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_trunk(
        &self,
        mut feat: Tensor,
        cond_eff: Tensor,
        b: usize,
        h: usize,
        w: usize,
        memory: Option<&Tensor>,
        prior_spatial: Option<&Tensor>,
        broadcast_prior_spatial: bool,
        collect_skips: bool,
        need_post_memory: bool,
    ) -> Result<EncoderMidOutput> {
        let ckpt = self.grad_checkpoint;
        let mut skips = if collect_skips { Vec::with_capacity(4) } else { Vec::new() };
        for lvl in &self.down_levels {
            for blk in &lvl.blocks {
                feat = run_adagn_res_block(blk, &feat, &cond_eff, ckpt)?;
            }
            if collect_skips {
                skips.push(feat.clone());
            }
            if let Some(ds) = &lvl.downsample {
                feat = ds.forward(&feat)?;
            }
        }

        let mid1 = run_adagn_res_block(&self.mid_res1, &feat, &cond_eff, ckpt)?;
        let (mid1, memory_out) = match &self.spatial_memory {
            Some(cell) => {
                let expected = [b, self.memory_channels, h / 8, w / 8];
                let h_in = match memory {
                    Some(h_prev) => {
                        if h_prev.dims() != expected {
                            return Err(OmniError::Invalid(format!(
                                "OmniDynamicsCore: memory shape {:?} does not match expected {expected:?}",
                                h_prev.dims()
                            )));
                        }
                        if h_prev.device() != mid1.device() {
                            return Err(OmniError::Invalid(format!(
                                "OmniDynamicsCore: memory device {:?} does not match model device {:?}",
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

        if !need_post_memory {
            return Ok(EncoderMidOutput { d3: mid1.clone(), cond_eff, mid1, memory_out, skips });
        }

        let mut mid = match prior_spatial {
            Some(ps) => {
                let expected_ps = if broadcast_prior_spatial {
                    [b / 2, mid1.dims()[1], mid1.dims()[2], mid1.dims()[3]]
                } else {
                    [mid1.dims()[0], mid1.dims()[1], mid1.dims()[2], mid1.dims()[3]]
                };
                if ps.dims() != expected_ps {
                    return Err(OmniError::Invalid(format!(
                        "OmniDynamicsCore: prior_spatial shape {:?} does not match expected {expected_ps:?}",
                        ps.dims(),
                    )));
                }
                add_broadcast_cfg(&mid1, &match_dtype(ps, mid1.dtype())?, broadcast_prior_spatial)?
            }
            None => mid1.clone(),
        };

        for attn in &self.mid_attn {
            mid = run_attn_block(attn, &self.rope2d, &mid, ckpt)?;
        }
        let d3 = run_adagn_res_block(&self.mid_res2, &mid, &cond_eff, ckpt)?;

        Ok(EncoderMidOutput { d3, cond_eff, mid1, memory_out, skips })
    }

    fn decode_up_out_feat(&self, d3: &Tensor, cond_eff: &Tensor, mut skips: Vec<Tensor>) -> Result<Tensor> {
        let ckpt = self.grad_checkpoint;
        let mut feat = d3.clone();
        for lvl in &self.up_levels {
            let skip = skips.pop().expect("balanced encoder/decoder skip stack");
            let skip_cast = match_dtype(&skip, feat.dtype())?;
            feat = Tensor::cat(&[feat, skip_cast], 1)?;
            for blk in &lvl.blocks {
                feat = run_adagn_res_block(blk, &feat, cond_eff, ckpt)?;
            }
            if let Some(us) = &lvl.upsample {
                feat = us.forward(&feat)?;
            }
        }
        let (scale, shift) = self.out_film.project(cond_eff)?;
        Ok(self.out_norm.forward_film_act(&feat, Some(&scale), Some(&shift), NormAct::Gelu)?)
    }

    /// Run the UNet upsampling decoder, output FiLM/norm/conv, optional [`OmniRewardDoneHead`],
    /// and `x1`-residual velocity conversion on precomputed encoder/bottleneck outputs `(d3,
    /// cond_eff, skips)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn decode_velocity(
        &self,
        d3: &Tensor,
        cond_eff: &Tensor,
        skips: Vec<Tensor>,
        mid1: Option<&Tensor>,
        x_t: &Tensor,
        c_last: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        obj_grounding: Option<ObjGrounding<'_>>,
        compute_reward_done: bool,
    ) -> Result<(Tensor, Option<Tensor>, Option<Tensor>)> {
        let b = x_t.dims4()?.0;
        let out_feat = self.decode_up_out_feat(d3, cond_eff, skips)?;
        let (reward, done_logits) = if compute_reward_done {
            match &self.reward_done_head {
                Some(head) => {
                    let mid = mid1.ok_or_else(|| {
                        OmniError::Invalid(
                            "OmniDynamicsCore::decode_velocity: missing mid1 for reward head".into(),
                        )
                    })?;
                    let (r, d) = head.forward_with_grounding(mid, &out_feat, cond_eff, obj_grounding)?;
                    (Some(r), Some(d))
                }
                None => (None, None),
            }
        } else {
            (None, None)
        };
        let delta = self.out_conv.forward(&out_feat)?;
        drop(out_feat);

        // Rectified-Flow x1-residual parameterization:
        //   x1_hat = (1 - tau) * c_last + delta,   v = (x1_hat - x_t) / max(1 - t, 0.05)
        let out_dt = delta.dtype();
        let c_last_c = match_dtype(c_last, out_dt)?;
        let x_t_c = match_dtype(x_t, out_dt)?;
        let keep_ctx = match_dtype(&tau.reshape([b, 1, 1, 1])?.rsub_scalar(1.0)?, out_dt)?;
        let x1_hat = c_last_c.mul(&keep_ctx)?.add(&delta)?;
        let denom = match_dtype(&t.reshape([b, 1, 1, 1])?.rsub_scalar(1.0)?.maximum_scalar(0.05)?, out_dt)?;
        let velocity = x1_hat.sub(&x_t_c)?.div(&denom)?;

        Ok((velocity, reward, done_logits))
    }

    /// Run one Rectified Flow velocity evaluation with optional memory, Vision → World priors,
    /// and a toggle for skipping [`OmniRewardDoneHead`] when callers discard reward/done outputs.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_opts(
        &self,
        x_t: &Tensor,
        context: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        action: &Tensor,
        memory: Option<&Tensor>,
        prior_spatial: Option<&Tensor>,
        prior_cond: Option<&Tensor>,
        obj_grounding: Option<(&Tensor, &Tensor)>,
        compute_reward_done: bool,
    ) -> Result<DynamicsOutput> {
        self.forward_inner(
            x_t,
            context,
            t,
            tau,
            action,
            memory,
            prior_spatial,
            prior_cond,
            obj_grounding.map(|(s3, dn3)| ObjGrounding::Raw(s3, dn3)),
            compute_reward_done,
        )
    }

    /// Internal velocity evaluation allowing multi-step ODE loops to skip [`OmniRewardDoneHead`]
    /// on intermediate/CFG-unconditional evaluations (`compute_reward_done = false`) and accept
    /// pre-pooled object grounding (`ObjGrounding::Pooled`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_inner(
        &self,
        x_t: &Tensor,
        context: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        action: &Tensor,
        memory: Option<&Tensor>,
        prior_spatial: Option<&Tensor>,
        prior_cond: Option<&Tensor>,
        obj_grounding: Option<ObjGrounding<'_>>,
        compute_reward_done: bool,
    ) -> Result<DynamicsOutput> {
        let enc = self.forward_encoder_mid(
            x_t,
            context,
            t,
            tau,
            action,
            memory,
            prior_spatial,
            prior_cond,
            true,
            true,
        )?;
        let c_z = self.latent_channels;
        let c_last = context.narrow(1, c_z * (self.context_len - 1), c_z)?;
        let mid1 = (compute_reward_done && self.reward_done_head.is_some()).then_some(&enc.mid1);
        let (velocity, reward, done_logits) = self.decode_velocity(
            &enc.d3,
            &enc.cond_eff,
            enc.skips,
            mid1,
            x_t,
            &c_last,
            t,
            tau,
            obj_grounding,
            compute_reward_done,
        )?;
        Ok(DynamicsOutput {
            velocity,
            reward,
            done_logits,
            memory_out: enc.memory_out,
            d3: enc.d3,
            cond_eff: enc.cond_eff,
        })
    }
}

/// Internal output returned by [`OmniDynamicsCore::forward_cfg_batched`].
pub(crate) struct CfgDynamicsOutput {
    pub velocity_2b: Tensor,
    pub reward: Option<Tensor>,
    pub done_logits: Option<Tensor>,
    pub memory_out: Option<Tensor>,
    pub d3_cond: Option<Tensor>,
    pub cond_eff_cond: Option<Tensor>,
}

/// Velocity-skipping bottleneck + optional reward/done output from
/// [`OmniDynamicsCore::forward_prior_and_reward`].
pub(crate) struct PriorAndRewardOutput {
    pub d3: Tensor,
    pub cond_eff: Tensor,
    pub memory_out: Option<Tensor>,
    pub reward: Option<Tensor>,
    pub done_logits: Option<Tensor>,
}

impl OmniDynamicsCore {
    /// Run a single `2 * B` batched CFG dynamics pass (`[cond; uncond]`), evaluating
    /// [`OmniRewardDoneHead`] ONLY on the leading `B` conditioned slice and returning tight dense
    /// leading-`B` `memory_out` and bottleneck `(d3_cond, cond_eff_cond)` only when requested.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_cfg_batched(
        &self,
        x_2b: &Tensor,
        context_2b: &Tensor,
        t_2b: &Tensor,
        tau_2b: &Tensor,
        action_2b: &Tensor,
        memory_2b: Option<&Tensor>,
        prior_spatial_2b: Option<&Tensor>,
        prior_cond_2b: Option<&Tensor>,
        obj_grounding_cond: Option<ObjGrounding<'_>>,
        cond_batch: usize,
        compute_reward_done: bool,
        return_memory: bool,
        return_bottleneck: bool,
    ) -> Result<CfgDynamicsOutput> {
        let b2 = x_2b.dims4()?.0;
        if cond_batch == 0 || b2 != cond_batch.saturating_mul(2) {
            return Err(OmniError::Invalid(format!(
                "OmniDynamicsCore::forward_cfg_batched: x_2b batch {b2} != 2 * cond_batch ({cond_batch})"
            )));
        }
        let enc = self.forward_encoder_mid(
            x_2b,
            context_2b,
            t_2b,
            tau_2b,
            action_2b,
            memory_2b,
            prior_spatial_2b,
            prior_cond_2b,
            true,
            true,
        )?;
        let out_feat_2b = self.decode_up_out_feat(&enc.d3, &enc.cond_eff, enc.skips)?;
        let (reward, done_logits) = if compute_reward_done {
            match &self.reward_done_head {
                Some(head) => {
                    let mid_cond = enc.mid1.narrow(0, 0, cond_batch)?;
                    let out_cond = out_feat_2b.narrow(0, 0, cond_batch)?;
                    let cond_cond = enc.cond_eff.narrow(0, 0, cond_batch)?;
                    let (r, d) =
                        head.forward_with_grounding(&mid_cond, &out_cond, &cond_cond, obj_grounding_cond)?;
                    (Some(r), Some(d))
                }
                None => (None, None),
            }
        } else {
            (None, None)
        };
        let delta_2b = self.out_conv.forward(&out_feat_2b)?;
        drop(out_feat_2b);

        let c_z = self.latent_channels;
        let c_last_2b = context_2b.narrow(1, c_z * (self.context_len - 1), c_z)?;
        let out_dt = delta_2b.dtype();
        let c_last_c = match_dtype(&c_last_2b, out_dt)?;
        let x_t_c = match_dtype(x_2b, out_dt)?;
        let keep_ctx = match_dtype(&tau_2b.reshape([b2, 1, 1, 1])?.rsub_scalar(1.0)?, out_dt)?;
        let x1_hat = c_last_c.mul(&keep_ctx)?.add(&delta_2b)?;
        let denom =
            match_dtype(&t_2b.reshape([b2, 1, 1, 1])?.rsub_scalar(1.0)?.maximum_scalar(0.05)?, out_dt)?;
        let velocity_2b = x1_hat.sub(&x_t_c)?.div(&denom)?;

        let memory_out = if return_memory {
            match enc.memory_out {
                Some(m) => Some(tight_leading_batch(&m, cond_batch)?),
                None => None,
            }
        } else {
            None
        };
        let (d3_cond, cond_eff_cond) = if return_bottleneck {
            (Some(enc.d3.narrow(0, 0, cond_batch)?), Some(enc.cond_eff.narrow(0, 0, cond_batch)?))
        } else {
            (None, None)
        };
        Ok(CfgDynamicsOutput { velocity_2b, reward, done_logits, memory_out, d3_cond, cond_eff_cond })
    }

    /// Velocity-skipping evaluation returning [`PriorAndRewardOutput`].
    ///
    /// Used by 1-step non-CFG `TemporalDetectEngine::compute_next_prior` where pixel-space velocity
    /// (`out_conv`, `x1_hat`, `velocity`) is discarded: skips the entire UNet decoder when
    /// `compute_reward_done == false` or `reward_done_head` is absent, and skips `out_conv` +
    /// residual velocity math when reward/done is requested.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_prior_and_reward(
        &self,
        x_t: &Tensor,
        context: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        action: &Tensor,
        memory: Option<&Tensor>,
        prior_spatial: Option<&Tensor>,
        prior_cond: Option<&Tensor>,
        obj_grounding: Option<ObjGrounding<'_>>,
        compute_reward_done: bool,
    ) -> Result<PriorAndRewardOutput> {
        let Some(head) = self.reward_done_head.as_ref().filter(|_| compute_reward_done) else {
            let (d3, cond_eff, memory_out) = self.forward_bottleneck_with_memory(
                x_t,
                context,
                t,
                tau,
                action,
                memory,
                prior_spatial,
                prior_cond,
            )?;
            return Ok(PriorAndRewardOutput { d3, cond_eff, memory_out, reward: None, done_logits: None });
        };
        let enc = self.forward_encoder_mid(
            x_t,
            context,
            t,
            tau,
            action,
            memory,
            prior_spatial,
            prior_cond,
            true,
            true,
        )?;
        let out_feat = self.decode_up_out_feat(&enc.d3, &enc.cond_eff, enc.skips)?;
        let (reward, done_logits) =
            head.forward_with_grounding(&enc.mid1, &out_feat, &enc.cond_eff, obj_grounding)?;
        Ok(PriorAndRewardOutput {
            d3: enc.d3,
            cond_eff: enc.cond_eff,
            memory_out: enc.memory_out,
            reward: Some(reward),
            done_logits: Some(done_logits),
        })
    }
}

impl Module for OmniDynamicsCore {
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

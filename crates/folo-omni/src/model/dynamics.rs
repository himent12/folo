//! 4-level AdaGN + 2-D RoPE Rectified Flow dynamics UNet ([`OmniDynamicsCore`]) and
//! object-grounded multi-scale symlog reward & done head ([`OmniRewardDoneHead`]).

mod ode_hoist;
mod reward_head;

use std::sync::Arc;

#[cfg(not(target_arch = "wasm32"))]
use folo_core::UnaryOp;
use folo_core::rng::Rng;
use folo_core::{DType, NormAct, Tensor};
use folo_nn::{Conv2d, Conv2dConfig, FiLM, Forward, GroupNorm, Module, RoPE2d};
use folo_world::{AdaGnResBlock, BottleneckAttnBlock, CondEmbed, SpatialMemoryCell};

pub(crate) use ode_hoist::{OdePairMode, PreparedOdeCond, midpoint_two_lanes};
use ode_hoist::{add_broadcast_cfg, tight_leading_batch};
pub(crate) use reward_head::ObjGrounding;
pub use reward_head::OmniRewardDoneHead;

use super::memory_gate::MemoryWriteGate;
use super::ops::{match_dtype, run_adagn_res_block, run_attn_block_windowed, safe_groups};
use crate::config::OmniModelConfig;
use crate::error::{OmniError, Result, ensure_omni};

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
        Ok(Self { conv: Conv2d::try_new(Conv2dConfig::new(in_ch, out_ch, 3).padding(1), rng)? })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(y) = super::upsample::coarse_projection(x, &self.conv)? {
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

pub(crate) struct EncoderMidOutput {
    pub(crate) d3: Tensor,
    pub(crate) cond_eff: Tensor,
    pub(crate) mid1: Tensor,
    pub(crate) memory_out: Option<Tensor>,
    pub(crate) skips: Vec<Tensor>,
}

pub(crate) struct DynamicsOutput {
    pub velocity: Tensor,
    pub reward: Option<Tensor>,
    pub done_logits: Option<Tensor>,
    pub memory_out: Option<Tensor>,
    pub d3: Tensor,
    pub cond_eff: Tensor,
}

pub(crate) struct CfgDynamicsOutput {
    pub velocity_2b: Tensor,
    pub reward: Option<Tensor>,
    pub done_logits: Option<Tensor>,
    pub memory_out: Option<Tensor>,
    pub d3_cond: Option<Tensor>,
    pub cond_eff_cond: Option<Tensor>,
}

pub(crate) struct PriorAndRewardOutput {
    pub d3: Tensor,
    pub cond_eff: Tensor,
    pub memory_out: Option<Tensor>,
    pub reward: Option<Tensor>,
    pub done_logits: Option<Tensor>,
}

/// Rectified-Flow `x1`-residual velocity conversion:
/// `x1_hat = (1 - tau) * c_last + delta`, `v = (x1_hat - x_t) / max(1 - t, 0.05)`.
fn residual_velocity(
    delta: &Tensor,
    x_t: &Tensor,
    c_last: &Tensor,
    t: &Tensor,
    tau: &Tensor,
    b: usize,
) -> Result<Tensor> {
    let out_dt = delta.dtype();
    let keep_ctx = match_dtype(&tau.reshape([b, 1, 1, 1])?.rsub_scalar(1.0)?, out_dt)?;
    let x1_hat = match_dtype(c_last, out_dt)?.mul(&keep_ctx)?.add(delta)?;
    let denom = match_dtype(&t.reshape([b, 1, 1, 1])?.rsub_scalar(1.0)?.maximum_scalar(0.05)?, out_dt)?;
    Ok(x1_hat.sub(&match_dtype(x_t, out_dt)?)?.div(&denom)?)
}

/// 4-level AdaGN Rectified Flow dynamics UNet (`H, H/2, H/4, H/8`).
pub struct OmniDynamicsCore {
    latent_channels: usize,
    context_len: usize,
    memory_channels: usize,
    attn_window: usize,
    grad_checkpoint: bool,
    in_conv: Conv2d,
    cond_embed: CondEmbed,
    down_levels: Vec<DownLevel>,
    mid_res1: Arc<AdaGnResBlock>,
    memory_gate: Option<MemoryWriteGate>,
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
        let (ch, groups, cond_dim) = (spec.dynamics, spec.groups, spec.cond_dim);
        let in_conv =
            Conv2d::try_new(Conv2dConfig::new(config.dynamics_in_channels(), ch[0], 3).padding(1), rng)?;
        let cond_embed = CondEmbed::new(spec.time_dim, cond_dim, config.context_len, &config.action, rng)?;

        let down_levels = (0..4)
            .map(|level| {
                let c = ch[level];
                let blocks = (0..spec.blocks_per_level)
                    .map(|_| Ok(Arc::new(AdaGnResBlock::new(c, c, cond_dim, groups, rng)?)))
                    .collect::<Result<Vec<_>>>()?;
                let downsample = (level < 3)
                    .then(|| {
                        Conv2d::try_new(Conv2dConfig::new(c, ch[level + 1], 3).stride(2).padding(1), rng)
                    })
                    .transpose()?;
                Ok(DownLevel { blocks, downsample })
            })
            .collect::<Result<Vec<_>>>()?;

        let mid_c = ch[3];
        let mid_res1 = Arc::new(AdaGnResBlock::new(mid_c, mid_c, cond_dim, groups, rng)?);
        let spatial_memory = (config.memory_channels > 0)
            .then(|| {
                SpatialMemoryCell::new_with_horizon(
                    mid_c,
                    config.memory_channels,
                    config.memory_horizon_steps,
                    rng,
                )
            })
            .transpose()?;
        let memory_gate =
            config.memory_object_gating.then(|| MemoryWriteGate::new(mid_c, groups, rng)).transpose()?;
        let rope2d = Arc::new(RoPE2d::new(mid_c / spec.attn_heads, config.max_grid_hw, config.max_grid_hw)?);
        let mid_attn = (0..spec.attn_layers)
            .map(|_| Ok(Arc::new(BottleneckAttnBlock::new(mid_c, spec.attn_heads, groups, rng)?)))
            .collect::<Result<Vec<_>>>()?;
        let mid_res2 = Arc::new(AdaGnResBlock::new(mid_c, mid_c, cond_dim, groups, rng)?);

        let up_levels = (0..4)
            .rev()
            .map(|level| {
                let c = ch[level];
                let mut blocks = Vec::with_capacity(spec.blocks_per_level);
                blocks.push(Arc::new(AdaGnResBlock::new(2 * c, c, cond_dim, groups, rng)?));
                for _ in 1..spec.blocks_per_level {
                    blocks.push(Arc::new(AdaGnResBlock::new(c, c, cond_dim, groups, rng)?));
                }
                let upsample = (level > 0).then(|| UpStage::new(c, ch[level - 1], rng)).transpose()?;
                Ok(UpLevel { blocks, upsample })
            })
            .collect::<Result<Vec<_>>>()?;

        let c_z = config.latent_channels;
        let out_norm = GroupNorm::new(safe_groups(groups, ch[0]), ch[0])?;
        let out_film = FiLM::new(cond_dim, ch[0])?;
        let out_conv = Conv2d::from_tensors(
            Conv2dConfig::new(ch[0], c_z, 3).padding(1),
            Tensor::zeros([c_z, ch[0], 3, 3]).requires_grad_(),
            Some(Tensor::zeros([c_z]).requires_grad_()),
        )?;
        let reward_done_head = config
            .predict_reward_done
            .then(|| {
                OmniRewardDoneHead::new(
                    mid_c,
                    ch[0],
                    cond_dim,
                    config.num_classes,
                    spec.neck[0],
                    config.object_prior,
                    rng,
                )
            })
            .transpose()?;

        Ok(Self {
            latent_channels: c_z,
            context_len: config.context_len,
            memory_channels: config.memory_channels,
            attn_window: config.attn_window,
            grad_checkpoint: config.grad_checkpoint,
            in_conv,
            cond_embed,
            down_levels,
            mid_res1,
            memory_gate,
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

    #[inline]
    pub(crate) fn has_reward_done(&self) -> bool {
        self.reward_done_head.is_some()
    }

    #[inline]
    pub(crate) fn has_memory_gate(&self) -> bool {
        self.memory_gate.is_some()
    }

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
        let (d3, cond_eff, _) = self.forward_bottleneck_with_memory(
            x_t,
            context,
            t,
            tau,
            action,
            memory,
            prior_spatial,
            prior_cond,
        )?;
        Ok((d3, cond_eff))
    }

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

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_memory_only(
        &self,
        x_t: &Tensor,
        context: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        action: &Tensor,
        memory: Option<&Tensor>,
        prior_spatial: Option<&Tensor>,
        prior_cond: Option<&Tensor>,
    ) -> Result<Option<Tensor>> {
        Ok(self
            .forward_encoder_mid(
                x_t,
                context,
                t,
                tau,
                action,
                memory,
                prior_spatial,
                prior_cond,
                false,
                false,
            )?
            .memory_out)
    }

    /// Roll [`SpatialMemoryCell`] forward `gap_steps` consecutive occluded/background steps under
    /// `no_grad()` in O(1) autograd VRAM, computing the UNet encoder + `mid_res1` bottleneck ONCE
    /// for the fixed occluded context and iterating `SpatialMemoryCell::forward` `gap_steps` times.
    #[cfg(not(target_arch = "wasm32"))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn roll_memory_gap_no_grad(
        &self,
        x_t: &Tensor,
        context: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        action: &Tensor,
        memory: &Tensor,
        prior_cond: Option<&Tensor>,
        gap_steps: usize,
    ) -> Result<Tensor> {
        let Some(cell) = &self.spatial_memory else {
            return Ok(memory.detach());
        };
        if gap_steps == 0 {
            return Ok(memory.detach());
        }
        let _ng = folo_core::no_grad();
        let c_z = self.latent_channels;
        let (b, cx, h, w) = x_t.dims4().map_err(|_| {
            OmniError::Invalid(format!(
                "OmniDynamicsCore::roll_memory_gap_no_grad: x_t must be [B, {c_z}, H, W], got {:?}",
                x_t.dims()
            ))
        })?;
        ensure_omni!(
            cx == c_z,
            "OmniDynamicsCore::roll_memory_gap_no_grad: x_t must have {c_z} channels, got {cx}"
        );
        ensure_omni!(
            h >= 8 && w >= 8 && h.is_multiple_of(8) && w.is_multiple_of(8),
            "OmniDynamicsCore::roll_memory_gap_no_grad: spatial size {h}x{w} must be >= 8 and divisible by 8"
        );
        let expected_cc = c_z * self.context_len;
        ensure_omni!(
            context.dims() == [b, expected_cc, h, w],
            "OmniDynamicsCore::roll_memory_gap_no_grad: context shape {:?} != [{b}, {expected_cc}, {h}, {w}]",
            context.dims()
        );
        let expected_mem = [b, self.memory_channels, h / 8, w / 8];
        ensure_omni!(
            memory.dims() == expected_mem,
            "OmniDynamicsCore::roll_memory_gap_no_grad: memory shape {:?} != {expected_mem:?}",
            memory.dims()
        );
        let base_cond = self.cond_embed.forward(t, tau, action, b)?;
        let cond_eff = match prior_cond {
            Some(pc) => base_cond.add(&match_dtype(pc, base_cond.dtype())?)?,
            None => base_cond,
        };
        let inp = Tensor::cat(&[x_t.detach(), match_dtype(&context.detach(), x_t.dtype())?], 1)?;
        let mut feat = self.in_conv.forward(&inp)?;
        for lvl in &self.down_levels {
            for blk in &lvl.blocks {
                feat = run_adagn_res_block(blk, &feat, &cond_eff, false)?;
            }
            if let Some(ds) = &lvl.downsample {
                feat = ds.forward(&feat)?;
            }
        }
        let mid1 = run_adagn_res_block(&self.mid_res1, &feat, &cond_eff, false)?;
        // Precompute `feat_proj = proj_in(norm(mid1))` ONCE outside the gap loop and iterate only
        // the recurrent GRU gates + candidate update (skipping redundant `norm`/`proj_in` and
        // discarded `out_norm`/`fuse_out` projections on every step).
        let feat_norm = cell.norm.forward(&mid1)?;
        let feat_proj = cell.proj_in.forward(&feat_norm)?;
        let is_gpu = mid1.device().is_gpu();
        let mem_ch = cell.mem_channels();
        let gates_p = cell.gates_conv.config().params();
        let cand_p = cell.cand_conv.config().params();
        let mut h_cur = memory.detach();
        for _ in 0..gap_steps {
            let h_in = match_dtype(&h_cur, feat_proj.dtype())?;
            let (z, h_cand) = if is_gpu {
                let gates = Tensor::conv2d_act_cat(
                    &[&feat_proj, &h_in],
                    &cell.gates_conv.weight,
                    cell.gates_conv.bias.as_ref(),
                    &gates_p,
                    Some(UnaryOp::Sigmoid),
                )?;
                let r = gates.narrow(1, 0, mem_ch)?;
                let z = gates.narrow(1, mem_ch, mem_ch)?;
                let h_in_r = match_dtype(&h_in, r.dtype())?;
                let rh = r.mul(&h_in_r)?;
                let feat_proj_c = match_dtype(&feat_proj, rh.dtype())?;
                let h_cand = Tensor::conv2d_act_cat(
                    &[&feat_proj_c, &rh],
                    &cell.cand_conv.weight,
                    cell.cand_conv.bias.as_ref(),
                    &cand_p,
                    Some(UnaryOp::Tanh),
                )?;
                (z, h_cand)
            } else {
                let gate_in = Tensor::cat(&[feat_proj.clone(), h_in.clone()], 1)?;
                let gates = cell.gates_conv.forward(&gate_in)?;
                let r = gates.narrow(1, 0, mem_ch)?.sigmoid()?;
                let z = gates.narrow(1, mem_ch, mem_ch)?.sigmoid()?;
                let rh = r.mul(&match_dtype(&h_in, r.dtype())?)?;
                let cand_in = Tensor::cat(&[match_dtype(&feat_proj, rh.dtype())?, rh], 1)?;
                let h_cand = cell.cand_conv.forward(&cand_in)?.tanh()?;
                (z, h_cand)
            };
            let carry_dt = if cell.max_horizon_steps() > 0 { DType::F32 } else { h_cand.dtype() };
            let z_c = match_dtype(&z, carry_dt)?;
            let h_in_c = match_dtype(&h_cur, carry_dt)?;
            let h_cand_c = match_dtype(&h_cand, carry_dt)?;
            h_cur = if is_gpu {
                h_in_c.add(&z_c.mul(&h_cand_c.sub(&h_in_c)?)?)?
            } else {
                z_c.rsub_scalar(1.0)?.mul(&h_in_c)?.add(&z_c.mul(&h_cand_c)?)?
            };
        }
        Ok(h_cur)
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
        ensure_omni!(cx == c_z, "OmniDynamicsCore: x_t must have {c_z} channels, got {cx}");
        ensure_omni!(
            h >= 8 && w >= 8 && h.is_multiple_of(8) && w.is_multiple_of(8),
            "OmniDynamicsCore: spatial size {h}x{w} must be >= 8 and divisible by 8"
        );
        let expected_cc = c_z * self.context_len;
        let (bc, cc, hc, wc) = context.dims4().map_err(|_| {
            OmniError::Invalid(format!(
                "OmniDynamicsCore: context must be [B, {expected_cc}, H, W], got {:?}",
                context.dims()
            ))
        })?;
        ensure_omni!(
            (bc, cc, hc, wc) == (b, expected_cc, h, w),
            "OmniDynamicsCore: context shape [{bc}, {cc}, {hc}, {wc}] does not match expected [{b}, {expected_cc}, {h}, {w}]"
        );
        ensure_omni!(
            self.spatial_memory.is_some() || memory.is_none(),
            "OmniDynamicsCore: received memory tensor for stateless model (memory_channels = 0)"
        );

        let base_cond = self.cond_embed.forward(t, tau, action, b)?;
        let cond_eff = match prior_cond {
            Some(pc) => {
                ensure_omni!(
                    pc.dims() == base_cond.dims(),
                    "OmniDynamicsCore: prior_cond shape {:?} does not match conditioning {:?}",
                    pc.dims(),
                    base_cond.dims()
                );
                base_cond.add(&match_dtype(pc, base_cond.dtype())?)?
            }
            None => base_cond,
        };

        let inp = Tensor::cat(&[x_t.clone(), match_dtype(context, x_t.dtype())?], 1)?;
        let feat = self.in_conv.forward(&inp)?;
        self.forward_trunk(
            feat,
            cond_eff,
            b,
            h,
            w,
            memory,
            prior_spatial,
            OdePairMode::Single,
            true,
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
        pair_mode: OdePairMode,
        return_memory: bool,
        collect_skips: bool,
        need_post_memory: bool,
    ) -> Result<EncoderMidOutput> {
        let broadcast_prior_spatial = pair_mode.is_paired();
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
            Some(cell) if pair_mode == OdePairMode::Antithetic => {
                self.step_spatial_memory_antithetic(cell, &mid1, h, w, memory, prior_spatial, return_memory)?
            }
            Some(cell) => {
                let expected = [b, self.memory_channels, h / 8, w / 8];
                let h_in = match memory {
                    Some(h_prev) => {
                        ensure_omni!(
                            h_prev.dims() == expected,
                            "OmniDynamicsCore: memory shape {:?} does not match expected {expected:?}",
                            h_prev.dims()
                        );
                        ensure_omni!(
                            h_prev.device() == mid1.device(),
                            "OmniDynamicsCore: memory device {:?} does not match model device {:?}",
                            h_prev.device(),
                            mid1.device()
                        );
                        h_prev.clone()
                    }
                    None => {
                        let init_dt = if cell.max_horizon_steps() > 0 { DType::F32 } else { mid1.dtype() };
                        Tensor::zeros_with(expected, init_dt, mid1.device())?
                    }
                };
                let (mid1_for_mem, write_gate) = match (&self.memory_gate, prior_spatial) {
                    (Some(gate), Some(ps)) => {
                        let d = mid1.dims();
                        let expected_ps =
                            [if broadcast_prior_spatial { b / 2 } else { d[0] }, d[1], d[2], d[3]];
                        ensure_omni!(
                            ps.dims() == expected_ps,
                            "OmniDynamicsCore: prior_spatial shape {:?} does not match expected {expected_ps:?}",
                            ps.dims()
                        );
                        let ps_c = match_dtype(ps, mid1.dtype())?;
                        let ps_full = if broadcast_prior_spatial {
                            Tensor::cat(&[ps_c.clone(), ps_c], 0)?
                        } else {
                            ps_c
                        };
                        let (m_in, wg) = gate.forward(&mid1, &ps_full)?;
                        (m_in, Some(wg))
                    }
                    _ => (mid1, None),
                };
                let (fused, h_next) = cell.forward_gated(&mid1_for_mem, Some(&h_in), write_gate.as_ref())?;
                (fused, Some(h_next))
            }
            None => (mid1, None),
        };

        if !need_post_memory {
            return Ok(EncoderMidOutput { d3: mid1.clone(), cond_eff, mid1, memory_out, skips });
        }

        let mut mid = match prior_spatial {
            Some(ps) => {
                let d = mid1.dims();
                let expected_ps = [if broadcast_prior_spatial { b / 2 } else { d[0] }, d[1], d[2], d[3]];
                ensure_omni!(
                    ps.dims() == expected_ps,
                    "OmniDynamicsCore: prior_spatial shape {:?} does not match expected {expected_ps:?}",
                    ps.dims()
                );
                add_broadcast_cfg(&mid1, &match_dtype(ps, mid1.dtype())?, broadcast_prior_spatial)?
            }
            None => mid1.clone(),
        };

        for (layer_idx, attn) in self.mid_attn.iter().enumerate() {
            let shift = if self.attn_window > 0 && layer_idx % 2 == 1 { self.attn_window / 2 } else { 0 };
            mid = run_attn_block_windowed(attn, &self.rope2d, &mid, self.attn_window, shift, ckpt)?;
        }
        let d3 = run_adagn_res_block(&self.mid_res2, &mid, &cond_eff, ckpt)?;
        Ok(EncoderMidOutput { d3, cond_eff, mid1, memory_out, skips })
    }

    fn decode_up_out_feat(&self, d3: &Tensor, cond_eff: &Tensor, mut skips: Vec<Tensor>) -> Result<Tensor> {
        let ckpt = self.grad_checkpoint;
        let mut feat = d3.clone();
        for lvl in &self.up_levels {
            let skip = match_dtype(&skips.pop().expect("balanced encoder/decoder skip stack"), feat.dtype())?;
            feat = Tensor::cat(&[feat, skip], 1)?;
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
        let (reward, done_logits) = match self.reward_done_head.as_ref().filter(|_| compute_reward_done) {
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
        };
        let delta = self.out_conv.forward(&out_feat)?;
        drop(out_feat);
        let velocity = residual_velocity(&delta, x_t, c_last, t, tau, b)?;
        Ok((velocity, reward, done_logits))
    }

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
        ensure_omni!(
            cond_batch > 0 && b2 == cond_batch.saturating_mul(2),
            "OmniDynamicsCore::forward_cfg_batched: x_2b batch {b2} != 2 * cond_batch ({cond_batch})"
        );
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
        let (reward, done_logits) = match self.reward_done_head.as_ref().filter(|_| compute_reward_done) {
            Some(head) => {
                let (r, d) = head.forward_with_grounding(
                    &enc.mid1.narrow(0, 0, cond_batch)?,
                    &out_feat_2b.narrow(0, 0, cond_batch)?,
                    &enc.cond_eff.narrow(0, 0, cond_batch)?,
                    obj_grounding_cond,
                )?;
                (Some(r), Some(d))
            }
            None => (None, None),
        };
        let delta_2b = self.out_conv.forward(&out_feat_2b)?;
        drop(out_feat_2b);

        let c_z = self.latent_channels;
        let c_last_2b = context_2b.narrow(1, c_z * (self.context_len - 1), c_z)?;
        let velocity_2b = residual_velocity(&delta_2b, x_2b, &c_last_2b, t_2b, tau_2b, b2)?;
        let memory_out = return_memory
            .then(|| enc.memory_out.as_ref().map(|m| tight_leading_batch(m, cond_batch)).transpose())
            .transpose()?
            .flatten();
        let (d3_cond, cond_eff_cond) = if return_bottleneck {
            (Some(enc.d3.narrow(0, 0, cond_batch)?), Some(enc.cond_eff.narrow(0, 0, cond_batch)?))
        } else {
            (None, None)
        };
        Ok(CfgDynamicsOutput { velocity_2b, reward, done_logits, memory_out, d3_cond, cond_eff_cond })
    }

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
        if let Some(gate) = &self.memory_gate {
            f("mid.memory_gate", gate);
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn training_checks_the_original_decoder_weight_before_backward() -> Result<()> {
        let stage = UpStage::new(2, 3, &mut Rng::seed(2316))?;
        let x = Tensor::ones([1, 2, 8, 8]).requires_grad_();
        let loss = stage.forward(&x)?.sum_all()?;
        folo_core::with_no_grad(|| stage.conv.weight.fill_assign(0.0))?;
        assert!(matches!(loss.backward(), Err(folo_core::Error::ModifiedInPlace { .. })));
        Ok(())
    }
}

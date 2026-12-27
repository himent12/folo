//! 4-level AdaGN + 2-D RoPE Rectified Flow dynamics UNet ([`OmniDynamicsCore`]) and
//! object-grounded multi-scale symlog reward & done head ([`OmniRewardDoneHead`]).

mod levels;
mod ode_hoist;
mod reward_head;

use std::sync::Arc;

#[cfg(not(target_arch = "wasm32"))]
use folo_core::UnaryOp;
use folo_core::rng::Rng;
use folo_core::{DType, NormAct, Tensor};
use folo_nn::{Conv2d, Conv2dConfig, FiLM, Forward, GroupNorm, Module, RoPE2d};
use folo_world::sampler::trajectory_midpoint;
use folo_world::{AdaGnResBlock, BottleneckAttnBlock, CondEmbed, SpatialMemoryCell};

use levels::{DownLevel, MidAttnBlock, UpLevel, UpStage};
pub(crate) use ode_hoist::{OdePairMode, PreparedOdeCond, midpoint_two_lanes};
use ode_hoist::{PreparedOdeOutput, add_broadcast_cfg};
pub(crate) use reward_head::ObjGrounding;
pub use reward_head::OmniRewardDoneHead;

use super::diff_attn_block::DiffBottleneckAttnBlock;
use super::fused_gpu::group_norm_film_act_infer;
use super::memory_gate::MemoryWriteGate;
use super::ops::{match_dtype, match_dtype_into, run_adagn_res_block_owned, safe_groups};
use crate::config::OmniModelConfig;
use crate::error::{OmniError, Result, ensure_omni};

/// Borrowed inputs to one dynamics evaluation, before any optional object prior.
#[derive(Clone, Copy)]
pub(crate) struct DynamicsInput<'a> {
    pub x_t: &'a Tensor,
    pub context: &'a Tensor,
    pub t: &'a Tensor,
    pub tau: &'a Tensor,
    pub action: &'a Tensor,
    pub memory: Option<&'a Tensor>,
}

/// Memory-only transitions stop before attention. Future features use the bottleneck
/// without retaining skips unless the decoder will also run.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum TrunkPath {
    Memory,
    Bottleneck,
    Decoder,
}

pub(crate) struct EncoderMidOutput {
    pub(crate) d3: Tensor,
    pub(crate) cond_eff: Tensor,
    pub(crate) mid1: Option<Tensor>,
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

pub(crate) struct PriorAndRewardOutput {
    pub d3: Tensor,
    pub cond_eff: Tensor,
    pub memory_out: Option<Tensor>,
    pub reward: Option<Tensor>,
    pub done_logits: Option<Tensor>,
}

fn checked_spatial_prior(prior: &Tensor, features: &Tensor, batch: usize) -> Result<Tensor> {
    let d = features.dims();
    let expected = [batch, d[1], d[2], d[3]];
    ensure_omni!(
        prior.dims() == expected,
        "OmniDynamicsCore: prior_spatial shape {:?} does not match expected {expected:?}",
        prior.dims()
    );
    match_dtype(prior, features.dtype())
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
    let x1_hat = {
        let keep_ctx = match_dtype(&tau.reshape([b, 1, 1, 1])?.rsub_scalar(1.0)?, out_dt)?;
        let scaled = match_dtype(c_last, out_dt)?.mul(&keep_ctx)?;
        drop(keep_ctx);
        scaled.add(delta)?
    };
    let diff = x1_hat.sub(&match_dtype(x_t, out_dt)?)?;
    drop(x1_hat);
    let denom = match_dtype(&t.reshape([b, 1, 1, 1])?.rsub_scalar(1.0)?.maximum_scalar(0.05)?, out_dt)?;
    Ok(diff.div(&denom)?)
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
    mid_attn: Vec<MidAttnBlock>,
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
        let rope_head_dim =
            if config.diff_attn { mid_c / (2 * spec.attn_heads) } else { mid_c / spec.attn_heads };
        let rope2d = Arc::new(RoPE2d::new(rope_head_dim, config.max_grid_hw, config.max_grid_hw)?);
        let mid_attn = (0..spec.attn_layers)
            .map(|layer_idx| {
                if config.diff_attn {
                    Ok(MidAttnBlock::Diff(Arc::new(DiffBottleneckAttnBlock::new(
                        mid_c,
                        spec.attn_heads,
                        groups,
                        layer_idx,
                        rng,
                    )?)))
                } else {
                    Ok(MidAttnBlock::Standard(Arc::new(BottleneckAttnBlock::new(
                        mid_c,
                        spec.attn_heads,
                        groups,
                        rng,
                    )?)))
                }
            })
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
        let input = DynamicsInput { x_t, context, t, tau, action, memory };
        Ok(self.forward_encoder_mid(input, prior_spatial, prior_cond, TrunkPath::Memory)?.memory_out)
    }

    fn validate_x_and_context(
        &self,
        x_t: &Tensor,
        context: &Tensor,
        caller: &str,
    ) -> Result<(usize, usize, usize)> {
        let c_z = self.latent_channels;
        let (b, cx, h, w) = x_t.dims4().map_err(|_| {
            OmniError::Invalid(format!("{caller}: x_t must be [B, {c_z}, H, W], got {:?}", x_t.dims()))
        })?;
        ensure_omni!(cx == c_z, "{caller}: x_t must have {c_z} channels, got {cx}");
        ensure_omni!(
            h >= 8 && w >= 8 && h.is_multiple_of(8) && w.is_multiple_of(8),
            "{caller}: spatial size {h}x{w} must be >= 8 and divisible by 8"
        );
        let expected_cc = c_z * self.context_len;
        ensure_omni!(
            context.dims() == [b, expected_cc, h, w],
            "{caller}: context shape {:?} does not match expected [{b}, {expected_cc}, {h}, {w}]",
            context.dims()
        );
        Ok((b, h, w))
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
        let (b, h, w) =
            self.validate_x_and_context(x_t, context, "OmniDynamicsCore::roll_memory_gap_no_grad")?;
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
        let feat = {
            let inp = Tensor::cat(&[x_t.detach(), match_dtype(&context.detach(), x_t.dtype())?], 1)?;
            self.in_conv.forward(&inp)?
        };
        let (mid1, _) = self.encode_down(feat, &cond_eff, false, false)?;
        drop(cond_eff);
        // Precompute `feat_proj = proj_in(norm(mid1))` ONCE outside the gap loop and iterate only
        // the recurrent GRU gates + candidate update (skipping redundant `norm`/`proj_in` and
        // discarded `out_norm`/`fuse_out` projections on every step).
        let is_gpu = mid1.device().is_gpu();
        let feat_proj = {
            let feat_norm = group_norm_film_act_infer(&cell.norm, &mid1, None, None, NormAct::None)?;
            drop(mid1);
            cell.proj_in.forward(&feat_norm)?
        };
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

    pub(super) fn forward_encoder_mid(
        &self,
        input: DynamicsInput<'_>,
        prior_spatial: Option<&Tensor>,
        prior_cond: Option<&Tensor>,
        path: TrunkPath,
    ) -> Result<EncoderMidOutput> {
        self.forward_encoder_mid_opts(input, prior_spatial, prior_cond, path, true, true)
    }

    pub(super) fn forward_encoder_mid_opts(
        &self,
        input: DynamicsInput<'_>,
        prior_spatial: Option<&Tensor>,
        prior_cond: Option<&Tensor>,
        path: TrunkPath,
        keep_mid1: bool,
        return_memory: bool,
    ) -> Result<EncoderMidOutput> {
        let DynamicsInput { x_t, context, t, tau, action, memory } = input;
        let (b, h, w) = self.validate_x_and_context(x_t, context, "OmniDynamicsCore")?;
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

        let feat = {
            let inp = Tensor::cat(&[x_t.clone(), match_dtype(context, x_t.dtype())?], 1)?;
            self.in_conv.forward(&inp)?
        };
        self.forward_trunk(
            feat,
            cond_eff,
            b,
            h,
            w,
            memory,
            prior_spatial,
            OdePairMode::Single,
            keep_mid1,
            return_memory,
            path,
        )
    }

    fn encode_down(
        &self,
        mut feat: Tensor,
        cond_eff: &Tensor,
        ckpt: bool,
        collect_skips: bool,
    ) -> Result<(Tensor, Vec<Tensor>)> {
        let mut skips = if collect_skips { Vec::with_capacity(4) } else { Vec::new() };
        for lvl in &self.down_levels {
            for blk in &lvl.blocks {
                feat = run_adagn_res_block_owned(blk, feat, cond_eff, ckpt)?;
            }
            if collect_skips {
                skips.push(feat.clone());
            }
            if let Some(ds) = &lvl.downsample {
                feat = ds.forward(&feat)?;
            }
        }

        let mid1 = run_adagn_res_block_owned(&self.mid_res1, feat, cond_eff, ckpt)?;
        Ok((mid1, skips))
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_trunk(
        &self,
        feat: Tensor,
        cond_eff: Tensor,
        b: usize,
        h: usize,
        w: usize,
        memory: Option<&Tensor>,
        prior_spatial: Option<&Tensor>,
        pair_mode: OdePairMode,
        keep_mid1: bool,
        return_memory: bool,
        path: TrunkPath,
    ) -> Result<EncoderMidOutput> {
        let broadcast_prior_spatial = pair_mode.is_paired();
        let ckpt = self.grad_checkpoint;
        let collect_skips = path == TrunkPath::Decoder;
        let (mut mid1, skips) = self.encode_down(feat, &cond_eff, ckpt, collect_skips)?;
        let prior_batch = if broadcast_prior_spatial { b / 2 } else { b };
        let memory_out = if let Some(cell) = &self.spatial_memory {
            let paired_noise = pair_mode == OdePairMode::Antithetic;
            let mem_batch = if paired_noise { 1 } else { b };
            let h_in = self.memory_input(cell, memory, &mid1, [mem_batch, h / 8, w / 8])?;
            let gated_prior = match (&self.memory_gate, prior_spatial) {
                (Some(gate), Some(ps)) => {
                    let ps = checked_spatial_prior(ps, &mid1, prior_batch)?;
                    let ps =
                        if pair_mode == OdePairMode::Cfg { Tensor::cat(&[ps.clone(), ps], 0)? } else { ps };
                    Some((gate, ps))
                }
                _ => None,
            };
            let apply_gate = |features: Tensor| -> Result<(Tensor, Option<Tensor>)> {
                match &gated_prior {
                    Some((gate, ps)) => {
                        let (input, weight) = gate.forward(&features, ps)?;
                        Ok((input, Some(weight)))
                    }
                    None => Ok((features, None)),
                }
            };
            if paired_noise {
                // Evaluate opposite noise at B=1 with the same incoming memory to
                // preserve the split-K reduction order of two sequential trajectories.
                let step = |lane| -> Result<(Tensor, Tensor)> {
                    let (features, write_gate) = apply_gate(mid1.narrow(0, lane, 1)?)?;
                    Ok(cell.forward_gated(&features, Some(&h_in), write_gate.as_ref())?)
                };
                let (f0, h0) = step(0)?;
                let (f1, h1) = step(1)?;
                drop(gated_prior);
                mid1 = Tensor::cat(&[f0, f1], 0)?;
                return_memory.then(|| trajectory_midpoint(&h0, &h1)).transpose()?
            } else {
                let (features, write_gate) = apply_gate(mid1)?;
                // Release the cast or doubled CFG prior before allocating the cell outputs.
                drop(gated_prior);
                let (fused, next) = cell.forward_gated(&features, Some(&h_in), write_gate.as_ref())?;
                mid1 = fused;
                return_memory.then_some(next)
            }
        } else {
            None
        };

        if path == TrunkPath::Memory {
            let d3 = mid1.clone();
            return Ok(EncoderMidOutput { d3, cond_eff, mid1: Some(mid1), memory_out, skips });
        }

        let retain_mid1 = keep_mid1 && self.reward_done_head.is_some();
        let (mut mid, saved_mid1) = match prior_spatial {
            Some(ps) => {
                let prior = checked_spatial_prior(ps, &mid1, prior_batch)?;
                let added = add_broadcast_cfg(&mid1, &prior, broadcast_prior_spatial)?;
                drop(prior);
                (added, retain_mid1.then_some(mid1))
            }
            None => {
                if retain_mid1 {
                    (mid1.clone(), Some(mid1))
                } else {
                    (mid1, None)
                }
            }
        };

        for (layer_idx, attn) in self.mid_attn.iter().enumerate() {
            let shift = if self.attn_window > 0 && layer_idx % 2 == 1 { self.attn_window / 2 } else { 0 };
            mid = attn.forward_windowed(&self.rope2d, &mid, self.attn_window, shift, ckpt)?;
        }
        let d3 = run_adagn_res_block_owned(&self.mid_res2, mid, &cond_eff, ckpt)?;
        Ok(EncoderMidOutput { d3, cond_eff, mid1: saved_mid1, memory_out, skips })
    }

    fn memory_input(
        &self,
        cell: &SpatialMemoryCell,
        memory: Option<&Tensor>,
        features: &Tensor,
        [batch, h, w]: [usize; 3],
    ) -> Result<Tensor> {
        let expected = [batch, self.memory_channels, h, w];
        let Some(prev) = memory else {
            let dtype = if cell.max_horizon_steps() > 0 { DType::F32 } else { features.dtype() };
            return Ok(Tensor::zeros_with(expected, dtype, features.device())?);
        };
        ensure_omni!(
            prev.dims() == expected,
            "OmniDynamicsCore: memory shape {:?} does not match expected {expected:?}",
            prev.dims()
        );
        ensure_omni!(
            prev.device() == features.device(),
            "OmniDynamicsCore: memory device {:?} does not match model device {:?}",
            prev.device(),
            features.device()
        );
        Ok(prev.clone())
    }

    fn decode_up_out_feat(
        &self,
        mut feat: Tensor,
        cond_eff: &Tensor,
        mut skips: Vec<Tensor>,
    ) -> Result<Tensor> {
        let ckpt = self.grad_checkpoint;
        for lvl in &self.up_levels {
            let skip =
                match_dtype_into(skips.pop().expect("balanced encoder/decoder skip stack"), feat.dtype())?;
            feat = Tensor::cat(&[feat, skip], 1)?;
            for blk in &lvl.blocks {
                feat = run_adagn_res_block_owned(blk, feat, cond_eff, ckpt)?;
            }
            if let Some(us) = &lvl.upsample {
                feat = us.forward(&feat)?;
            }
        }
        drop(skips);
        let (scale, shift) = self.out_film.project(cond_eff)?;
        group_norm_film_act_infer(&self.out_norm, &feat, Some(&scale), Some(&shift), NormAct::Gelu)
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
        let out_feat = self.decode_up_out_feat(d3.clone(), cond_eff, skips)?;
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

    pub(super) fn forward_velocity(
        &self,
        input: DynamicsInput<'_>,
        prior_spatial: Option<&Tensor>,
        prior_cond: Option<&Tensor>,
        obj_grounding: Option<ObjGrounding<'_>>,
        compute_reward_done: bool,
    ) -> Result<DynamicsOutput> {
        let enc = self.forward_encoder_mid_opts(
            input,
            prior_spatial,
            prior_cond,
            TrunkPath::Decoder,
            compute_reward_done,
            true,
        )?;
        let DynamicsInput { x_t, context, t, tau, .. } = input;
        let c_z = self.latent_channels;
        let c_last = context.narrow(1, c_z * (self.context_len - 1), c_z)?;
        let (velocity, reward, done_logits) = self.decode_velocity(
            &enc.d3,
            &enc.cond_eff,
            enc.skips,
            enc.mid1.as_ref(),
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
    pub(super) fn forward_cfg_batched(
        &self,
        input: DynamicsInput<'_>,
        prior_spatial: Option<&Tensor>,
        prior_cond: Option<&Tensor>,
        grounding: Option<ObjGrounding<'_>>,
        cond_batch: usize,
        compute_reward_done: bool,
        return_memory: bool,
        return_bottleneck: bool,
    ) -> Result<PreparedOdeOutput> {
        let b2 = input.x_t.dims4()?.0;
        ensure_omni!(
            cond_batch > 0 && b2 == cond_batch.saturating_mul(2),
            "OmniDynamicsCore::forward_cfg_batched: x_2b batch {b2} != 2 * cond_batch ({cond_batch})"
        );
        // The caller already duplicated the prior and memory. Only the decoder
        // selects the leading conditioned half in this path.
        let enc = self.forward_encoder_mid_opts(
            input,
            prior_spatial,
            prior_cond,
            TrunkPath::Decoder,
            compute_reward_done,
            return_memory,
        )?;
        self.decode_ode(
            enc,
            OdePairMode::Cfg,
            cond_batch,
            grounding,
            compute_reward_done,
            return_memory,
            return_bottleneck,
            |delta| {
                let c_z = self.latent_channels;
                let c_last = input.context.narrow(1, c_z * (self.context_len - 1), c_z)?;
                residual_velocity(delta, input.x_t, &c_last, input.t, input.tau, b2)
            },
        )
    }

    pub(super) fn forward_prior_and_reward(
        &self,
        input: DynamicsInput<'_>,
        prior_spatial: Option<&Tensor>,
        prior_cond: Option<&Tensor>,
        grounding: Option<ObjGrounding<'_>>,
        compute_reward_done: bool,
    ) -> Result<PriorAndRewardOutput> {
        let head = self.reward_done_head.as_ref().filter(|_| compute_reward_done);
        let path = if head.is_some() { TrunkPath::Decoder } else { TrunkPath::Bottleneck };
        let enc =
            self.forward_encoder_mid_opts(input, prior_spatial, prior_cond, path, head.is_some(), true)?;
        let (reward, done_logits) = if let Some(head) = head {
            let out_feat = self.decode_up_out_feat(enc.d3.clone(), &enc.cond_eff, enc.skips)?;
            let mid = enc.mid1.as_ref().expect("mid1 retained when reward head active");
            let (r, d) = head.forward_with_grounding(mid, &out_feat, &enc.cond_eff, grounding)?;
            (Some(r), Some(d))
        } else {
            (None, None)
        };
        Ok(PriorAndRewardOutput {
            d3: enc.d3,
            cond_eff: enc.cond_eff,
            memory_out: enc.memory_out,
            reward,
            done_logits,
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
            f(&format!("mid.attn.{i}"), attn);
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

    #[test]
    fn omni_consuming_neck_and_dynamics_preserve_bit_exact_parity_and_backward() -> Result<()> {
        use crate::model::FoloOmniModel;
        use crate::model::ops::GnResBlock;
        use crate::test_util::tiny_disc_cfg;

        let bits = |t: &Tensor| t.to_vec::<f32>().unwrap().into_iter().map(f32::to_bits).collect::<Vec<_>>();
        let mut rng = Rng::seed(5201);

        // 1. GnResBlock borrowed vs owned bit-exact parity (identity and projected skip).
        for (in_ch, out_ch) in [(8usize, 8usize), (16, 8)] {
            let blk = GnResBlock::new(in_ch, out_ch, 4, &mut rng)?;
            let x = Tensor::randn([2, in_ch, 8, 8], 0.0, 0.5, &mut rng);
            let _ng = folo_core::no_grad();
            let borrowed = folo_core::cpu::in_pool(|| blk.forward(&x))?;
            let owned = folo_core::cpu::in_pool(|| blk.forward_owned(x.clone()))?;
            assert_eq!(bits(&borrowed), bits(&owned), "GnResBlock {in_ch}->{out_ch}");
        }

        // 2. Consuming neck helpers match borrowed neck bit-identically (with & without p2_head).
        for p2_head in [false, true] {
            let cfg = tiny_disc_cfg(3).with_p2_head(p2_head).with_memory_channels(8).with_reward_done(true);
            let model = FoloOmniModel::new(cfg, &mut rng)?;
            model.eval();
            let img = Tensor::randn([1, 3, 32, 32], 0.0, 0.5, &mut rng);
            let _ng = folo_core::no_grad();
            let pyr = model.encoder.forward_neck_inputs(&img)?;
            let borrowed = model.neck.forward_from_inputs_opt(&pyr, true)?;
            let borrowed_n3 = model.neck.forward_n3_only(&pyr)?;
            let (owned, scene) = model.neck.forward_into_inputs_opt(pyr.clone(), true)?;
            let owned_n3 = model.neck.forward_into_n3_only(pyr.clone())?;
            assert_eq!(bits(&owned.n3), bits(&borrowed.n3));
            assert_eq!(bits(&owned.n4), bits(&borrowed.n4));
            assert_eq!(bits(&owned.n5), bits(&borrowed.n5));
            assert_eq!(owned.n2.as_ref().map(bits), borrowed.n2.as_ref().map(bits));
            assert_eq!(bits(&owned_n3), bits(&borrowed_n3));
            assert_eq!(bits(&scene), bits(&pyr.scene_vec));
        }

        // 3. FoloOmniModel pooled inference preserves live outputs across repeated calls and keeps
        //    training backward gradients finite and non-zero.
        let cfg = tiny_disc_cfg(3).with_memory_channels(8).with_reward_done(true);
        let model = FoloOmniModel::new(cfg, &mut rng)?;
        {
            let _ng = folo_core::no_grad();
            for (name, p) in model.named_parameters() {
                if name.contains("out_conv.") || name.contains("spatial_proj.") || name.contains("cond_fc2.")
                {
                    p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.05, &mut rng))?;
                }
            }
        }
        let x1 = Tensor::randn([1, 3, 32, 32], 0.0, 0.5, &mut rng);
        let ctx1 = Tensor::randn([1, 6, 32, 32], 0.0, 0.5, &mut rng);
        let t = Tensor::from_slice(&[0.25f32], [1])?;
        let tau = Tensor::zeros([1]);
        let act = Tensor::from_slice(&[0u32, 1], [1, 2])?;
        let mem1 = Tensor::randn([1, 8, 4, 4], 0.0, 0.2, &mut rng);

        {
            let _ng = folo_core::no_grad();
            let pctx1 = folo_core::cpu::in_pool(|| model.extract_perception_context(&ctx1))?;
            let out1 = folo_core::cpu::in_pool(|| {
                model.predict_velocity_omni(&x1, &ctx1, &t, &tau, &act, Some(&mem1), Some(&pctx1), true)
            })?;
            let (vb, rb, mb, f3b) = (
                bits(&out1.velocity),
                bits(out1.reward.as_ref().unwrap()),
                bits(out1.memory_out.as_ref().unwrap()),
                bits(&out1.future_pyramid.as_ref().unwrap().f3),
            );
            let x2 = Tensor::randn([1, 3, 32, 32], 0.0, 0.5, &mut rng);
            let _ = folo_core::cpu::in_pool(|| {
                model.predict_velocity_omni(&x2, &ctx1, &t, &tau, &act, Some(&mem1), Some(&pctx1), true)
            })?;
            assert_eq!(bits(&out1.velocity), vb);
            assert_eq!(bits(out1.reward.as_ref().unwrap()), rb);
            assert_eq!(bits(out1.memory_out.as_ref().unwrap()), mb);
            assert_eq!(bits(&out1.future_pyramid.as_ref().unwrap().f3), f3b);
        }

        let x_leaf = x1.detach().requires_grad_();
        let pctx = model.extract_perception_context(&ctx1)?;
        let out_g =
            model.predict_velocity_omni(&x_leaf, &ctx1, &t, &tau, &act, Some(&mem1), Some(&pctx), true)?;
        let fp = out_g.future_pyramid.as_ref().unwrap();
        let loss = out_g
            .velocity
            .square()?
            .mean_all()?
            .add(&out_g.reward.as_ref().unwrap().square()?.mean_all()?)?
            .add(&out_g.memory_out.as_ref().unwrap().square()?.mean_all()?)?
            .add(&fp.f3.square()?.mean_all()?)?;
        let grads = loss.backward()?;
        let dx = grads.get(&x_leaf).unwrap().to_vec::<f32>()?;
        assert!(dx.iter().all(|v| v.is_finite()) && dx.iter().any(|&v| v.abs() > 1e-6));
        Ok(())
    }
}

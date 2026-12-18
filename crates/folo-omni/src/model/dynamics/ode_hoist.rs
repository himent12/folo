//! ODE-invariant conditioning, `in_conv` context-branch hoisting, and scalar residual-velocity
//! decoding for [`OmniDynamicsCore`].
//!
//! Precomputes everything invariant across Rectified Flow ODE substeps (`hu(tau) + ha(action)`,
//! `conv3x3(context, W_ctx, bias)`, contiguous `W_x`, `(1 - tau) * c_last`, and CFG memory tiling)
//! ONCE before the ODE loop, running per-substep `ht(t)` on a `[1]` scalar tensor and sharing a
//! single `B`-batch `ctx_feat` across both `[cond; uncond]` CFG halves via zero-copy rank-2
//! broadcasting.

use folo_core::{DType, Device, Tensor, autocast_dtype, is_grad_enabled, no_grad};
use folo_nn::Forward;
use folo_world::SpatialMemoryCell;
use folo_world::sampler::trajectory_midpoint;

use super::super::ops::match_dtype;
use super::{ObjGrounding, OmniDynamicsCore};
use crate::error::{OmniError, Result, ensure_omni};

/// Scale factor matching `folo_world::CondEmbed` (`TIME_SCALE = 1000.0`).
const TIME_SCALE: f32 = 1000.0;

/// Batch-lane execution mode for [`PreparedOdeCond`] and [`OmniDynamicsCore::forward_prepared`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OdePairMode {
    /// Single trajectory (`eff_b = cond_batch`).
    Single,
    /// 2×-batched CFG (`[cond; uncond]`, `eff_b = 2 * cond_batch`); only lane `0..cond_batch`
    /// feeds reward/done, memory, and bottleneck outputs.
    Cfg,
    /// 2-lane batched opposite-noise (`[z; -z]`, `cond_batch == 1`, `eff_b = 2`); both lanes share
    /// the exact same conditioning, context, spatial prior, and incoming memory, and combine
    /// reward/done, memory, and bottleneck features via [`trajectory_midpoint`].
    Antithetic,
}

impl OdePairMode {
    #[inline]
    pub(crate) const fn is_paired(self) -> bool {
        !matches!(self, Self::Single)
    }
}

/// Average lanes 0 and 1 of a `[2, ...]` paired opposite-noise tensor into `[1, ...]` using
/// `folo_gpu::try_forecast_midpoint` on GPU (with exact overflow/subnormal-safe fallback on CPU).
pub(crate) fn midpoint_two_lanes(t: &Tensor) -> Result<Tensor> {
    Ok(trajectory_midpoint(&t.narrow(0, 0, 1)?, &t.narrow(0, 1, 1)?)?)
}

/// ODE-invariant conditioning, context projection, and `x1`-residual anchor state precomputed ONCE
/// before the multi-step ODE loop in [`crate::engine::sampler`].
pub(crate) struct PreparedOdeCond {
    pub(crate) cond_batch: usize,
    pub(crate) hw: [usize; 2],
    pub(crate) pair_mode: OdePairMode,
    pub(crate) hu: Tensor,
    pub(crate) ha: Tensor,
    pub(crate) prior_cond: Option<Tensor>,
    pub(crate) prior_spatial: Option<Tensor>,
    pub(crate) memory: Option<Tensor>,
    pub(crate) grounding: Option<Tensor>,
    pub(crate) hoisted_in_conv: Option<(Tensor, Tensor)>,
    pub(crate) unhoisted_context: Option<Tensor>,
    pub(crate) scaled_c_last: Tensor,
    pub(crate) input_dtype: DType,
    pub(crate) device: Device,
}

/// Output returned by [`OmniDynamicsCore::forward_prepared`], supporting both non-CFG (`[B]`) and
/// 2×-batched CFG (`[2 * B]`) passes while keeping `reward`, `done_logits`, `memory_out`, and
/// bottleneck `(d3_cond, cond_eff_cond)` strictly at the leading conditioned batch `B`.
pub(crate) struct PreparedOdeOutput {
    pub(crate) velocity: Tensor,
    pub(crate) reward: Option<Tensor>,
    pub(crate) done_logits: Option<Tensor>,
    pub(crate) memory_out: Option<Tensor>,
    pub(crate) d3_cond: Option<Tensor>,
    pub(crate) cond_eff_cond: Option<Tensor>,
}

/// Add a `[B, ...]` tensor `half` to either a matching `[B, ...]` tensor (`is_cfg == false`) or a
/// `[2 * B, ...]` CFG tensor (`is_cfg == true`, adding `half` identically to both `[cond; uncond]`
/// halves) using a zero-copy rank-2 `[2, N] + [1, N]` broadcast when both tensors are contiguous.
pub(super) fn add_broadcast_cfg(full: &Tensor, half: &Tensor, is_cfg: bool) -> Result<Tensor> {
    if !is_cfg {
        return Ok(full.add(half)?);
    }
    let half_elems = half.numel();
    debug_assert_eq!(full.numel(), 2 * half_elems);
    if full.is_contiguous() && half.is_contiguous() {
        let full_2 = full.reshape([2, half_elems])?;
        let half_1 = half.reshape([1, half_elems])?;
        Ok(full_2.add(&half_1)?.reshape(full.shape().clone())?)
    } else {
        let doubled = Tensor::cat(&[half.clone(), half.clone()], 0)?;
        Ok(full.add(&doubled)?)
    }
}

/// Copy the leading `batch` slice of a `2 * batch` tensor into a fresh tight buffer so GPU
/// `ForwardPlans` sees a whole dense output buffer (`storage.len() == numel()`).
pub(super) fn tight_leading_batch(t: &Tensor, batch: usize) -> Result<Tensor> {
    let lead = t.narrow(0, 0, batch)?;
    let _ng = no_grad();
    let dst = Tensor::zeros_like(&lead)?;
    dst.copy_from(&lead)?;
    Ok(dst)
}

/// Build a `[1]` device-resident tensor holding `val * TIME_SCALE` matching `CondEmbed::forward`'s
/// exact rounding for both `F32` (single op, zero multiply) and `F16` (preserving `f16(val) * 1000`
/// bit parity with unhoisted `CondEmbed`).
fn make_scaled_time_scalar(val: f32, dtype: DType, device: Device) -> Result<Tensor> {
    if val == 0.0 {
        Ok(Tensor::zeros_with([1], dtype, device)?)
    } else if dtype == DType::F32 {
        Ok(Tensor::full_with([1], (val * TIME_SCALE) as f64, DType::F32, device)?)
    } else {
        Ok(Tensor::full_with([1], val as f64, dtype, device)?.mul_scalar(TIME_SCALE)?)
    }
}

/// Pre-baked scalar Rectified Flow `x1`-residual velocity decoding:
///
/// ```text
/// x1_hat = scaled_c_last + delta   (where scaled_c_last = (1 - tau) * c_last)
/// v      = (x1_hat - x_t) * (1 / max(1 - t_val, 0.05))
/// ```
///
/// Avoids `[B, 1, 1, 1]` broadcasts, `rsub_scalar`, `maximum_scalar`, and elementwise `div`,
/// reducing 7 dispatches per ODE substep to 2 (at `t = 0`) or 3 (at `t > 0`).
pub(crate) fn decode_velocity_scalar(
    delta: &Tensor,
    x_t: &Tensor,
    scaled_c_last: &Tensor,
    t_val: f32,
    is_cfg: bool,
) -> Result<Tensor> {
    let out_dt = delta.dtype();
    let x_t_c = match_dtype(x_t, out_dt)?;
    let sc_c = match_dtype(scaled_c_last, out_dt)?;
    let x1_hat = add_broadcast_cfg(delta, &sc_c, is_cfg)?;
    let diff = x1_hat.sub(&x_t_c)?;
    let denom = (1.0f32 - t_val).max(0.05);
    if denom == 1.0 {
        Ok(diff)
    } else if diff.device().is_gpu() {
        Ok(diff.mul_scalar(1.0 / denom)?)
    } else {
        Ok(diff.div_scalar(denom)?)
    }
}

impl OmniDynamicsCore {
    /// Run [`SpatialMemoryCell`] (and optional [`super::super::memory_gate::MemoryWriteGate`]) at
    /// original `B = 1` width for each lane of a two-lane opposite-noise batch (`[z; -z]`), reading
    /// the exact same incoming `memory` and `prior_spatial` to preserve split-K reduction order.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn step_spatial_memory_antithetic(
        &self,
        cell: &SpatialMemoryCell,
        mid1: &Tensor,
        h: usize,
        w: usize,
        memory: Option<&Tensor>,
        prior_spatial: Option<&Tensor>,
        average_next_memory: bool,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let expected = [1, self.memory_channels, h / 8, w / 8];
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
        let ps_c = match (&self.memory_gate, prior_spatial) {
            (Some(_), Some(ps)) => {
                let d = mid1.dims();
                let expected_ps = [1, d[1], d[2], d[3]];
                ensure_omni!(
                    ps.dims() == expected_ps,
                    "OmniDynamicsCore: prior_spatial shape {:?} does not match expected {expected_ps:?}",
                    ps.dims()
                );
                Some(match_dtype(ps, mid1.dtype())?)
            }
            _ => None,
        };
        let run_lane = |lane: usize| -> Result<(Tensor, Tensor)> {
            let m = mid1.narrow(0, lane, 1)?;
            let (m_in, wg) = match (&self.memory_gate, ps_c.as_ref()) {
                (Some(gate), Some(ps)) => {
                    let (mi, g) = gate.forward(&m, ps)?;
                    (mi, Some(g))
                }
                _ => (m, None),
            };
            Ok(cell.forward_gated(&m_in, Some(&h_in), wg.as_ref())?)
        };
        let (fused0, next0) = run_lane(0)?;
        let (fused1, next1) = run_lane(1)?;
        let fused = Tensor::cat(&[fused0, fused1], 0)?;
        let mem_out = if average_next_memory { Some(trajectory_midpoint(&next0, &next1)?) } else { None };
        Ok((fused, mem_out))
    }

    /// Precompute all ODE-invariant conditioning and context tensors ONCE before the ODE loop.
    ///
    /// - For [`OdePairMode::Cfg`], `action` must already be the `[2 * cond_batch, ...]`
    ///   `[cond; uncond]` pair while `context`, `memory`, `prior_spatial`, `prior_cond`, and
    ///   `grounding` remain at batch `cond_batch`.
    /// - For [`OdePairMode::Antithetic`], `cond_batch` must be `1` and all inputs stay at batch
    ///   `1`, sharing one hoisted context convolution and one `CondEmbed` evaluation across both
    ///   `[z; -z]` lanes.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_ode_cond(
        &self,
        context: &Tensor,
        action: &Tensor,
        tau_val: f32,
        input_dtype: DType,
        device: Device,
        cond_batch: usize,
        pair_mode: OdePairMode,
        hoist_in_conv: bool,
        memory: Option<&Tensor>,
        prior_spatial: Option<&Tensor>,
        prior_cond: Option<&Tensor>,
        grounding: Option<&Tensor>,
    ) -> Result<PreparedOdeCond> {
        const C: &str = "OmniDynamicsCore::prepare_ode_cond";
        ensure_omni!(cond_batch > 0, "{C}: cond_batch must be > 0");
        ensure_omni!(
            pair_mode != OdePairMode::Antithetic || cond_batch == 1,
            "{C}: OdePairMode::Antithetic requires cond_batch == 1, got {cond_batch}"
        );
        let is_cfg = pair_mode == OdePairMode::Cfg;
        let is_paired = pair_mode.is_paired();
        let c_z = self.latent_channels;
        let expected_cc = c_z * self.context_len;
        let (bc, cc, h, w) = context.dims4().map_err(|_| {
            OmniError::Invalid(format!(
                "{C}: context must be [B, {expected_cc}, H, W], got {:?}",
                context.dims()
            ))
        })?;
        ensure_omni!(
            bc == cond_batch && cc == expected_cc,
            "{C}: context shape [{bc}, {cc}, {h}, {w}] != [{cond_batch}, {expected_cc}, {h}, {w}]"
        );
        ensure_omni!(
            h >= 8 && w >= 8 && h.is_multiple_of(8) && w.is_multiple_of(8),
            "{C}: spatial size {h}x{w} must be >= 8 and divisible by 8"
        );
        ensure_omni!(
            self.spatial_memory.is_some() || memory.is_none(),
            "OmniDynamicsCore: received memory tensor for stateless model (memory_channels = 0)"
        );

        // 1. Hoist `hu(tau)` on a `[1]` scalar tensor and `ha(action)` once for all ODE substeps.
        //    Keeping `hu` ([1, C]) and `ha` ([B or 2*B, C]) separate lets each substep compute
        //    `(ht + hu) + ha` with one tiny `[1, C]` add + one `[B, C]` add (saving a full `B`-row
        //    add before the loop AND matching `CondEmbed::forward`'s exact association order!).
        let tau_scaled = make_scaled_time_scalar(tau_val, input_dtype, device)?;
        let ue = self.cond_embed.tau_emb.forward(&tau_scaled)?;
        let ue = match_dtype(&ue, self.cond_embed.tau_fc1.weight.dtype())?;
        let hu = self.cond_embed.tau_fc2.forward(&self.cond_embed.tau_fc1.forward(&ue)?.gelu()?)?;
        let cond_rows = if is_cfg { cond_batch * 2 } else { cond_batch };
        let ha_raw = self.cond_embed.action.forward(action, cond_rows)?;
        let ha = match_dtype(&ha_raw, hu.dtype())?;

        // 2. Validate & prepare Vision -> World priors (kept at batch `cond_batch` even when paired!).
        let cond_dim = ha.dims()[1];
        let prior_cond = match prior_cond {
            Some(pc) => {
                ensure_omni!(
                    pc.dims() == [cond_batch, cond_dim],
                    "OmniDynamicsCore: prior_cond shape {:?} does not match conditioning [{cond_batch}, {cond_dim}]",
                    pc.dims()
                );
                let pc_c = match_dtype(pc, hu.dtype())?;
                Some(if is_paired { pc_c.contiguous()? } else { pc_c })
            }
            None => None,
        };
        let prior_spatial = match prior_spatial {
            Some(ps) => Some(if is_paired { ps.contiguous()? } else { ps.clone() }),
            None => None,
        };
        let memory = match memory {
            Some(m) if is_cfg => Some(Tensor::cat(&[m.clone(), m.clone()], 0)?),
            Some(m) => Some(m.clone()),
            None => None,
        };

        // 3. Hoist `in_conv` context branch (`conv3x3(context, W_ctx, bias)`) when reused across
        //    multiple ODE evaluations, CFG halves, or paired opposite-noise lanes.
        let ctx_cast = match_dtype(context, input_dtype)?;
        let gpu_f16_autocast = autocast_dtype() == Some(DType::F16)
            && !device.is_cpu()
            && folo_core::backend::computes_f16(device);
        let (hoisted_in_conv, unhoisted_context) = if hoist_in_conv {
            debug_assert_eq!(self.in_conv.config().groups, 1);
            let in_p = self.in_conv.config().params();
            let (w_in, b_in) =
                if !is_grad_enabled() && gpu_f16_autocast && self.in_conv.weight.dtype() == DType::F32 {
                    (
                        self.in_conv.weight.to_f16_cached()?,
                        self.in_conv.bias.as_ref().map(Tensor::to_f16_cached).transpose()?,
                    )
                } else {
                    (self.in_conv.weight.clone(), self.in_conv.bias.clone())
                };
            let w_x = w_in.narrow(1, 0, c_z)?.contiguous()?;
            let w_ctx = w_in.narrow(1, c_z, expected_cc)?;
            let ctx_feat = ctx_cast.conv2d_with(&w_ctx, b_in.as_ref(), &in_p)?;
            (Some((w_x, ctx_feat)), None)
        } else {
            let unhoisted = if is_paired { Tensor::cat(&[ctx_cast.clone(), ctx_cast], 0)? } else { ctx_cast };
            (None, Some(unhoisted))
        };

        // 4. Pre-scale `(1 - tau) * c_last` once at batch `cond_batch`.
        let c_last = context.narrow(1, c_z * (self.context_len - 1), c_z)?;
        let out_dt = if gpu_f16_autocast && self.out_conv.weight.dtype() == DType::F32 {
            DType::F16
        } else {
            self.out_conv.weight.dtype()
        };
        let c_last_c = match_dtype(&c_last, out_dt)?;
        let scaled_c_last = if tau_val == 0.0 {
            if is_paired { c_last_c.contiguous()? } else { c_last_c }
        } else {
            c_last_c.mul_scalar(1.0 - tau_val)?
        };

        Ok(PreparedOdeCond {
            cond_batch,
            hw: [h, w],
            pair_mode,
            hu,
            ha,
            prior_cond,
            prior_spatial,
            memory,
            grounding: grounding.cloned(),
            hoisted_in_conv,
            unhoisted_context,
            scaled_c_last,
            input_dtype,
            device,
        })
    }

    /// Evaluate one ODE substep consuming [`PreparedOdeCond`] with scalar flow time `t_val`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_prepared(
        &self,
        x_in: &Tensor,
        prepared: &PreparedOdeCond,
        t_val: f32,
        compute_reward_done: bool,
        return_memory: bool,
        return_bottleneck: bool,
    ) -> Result<PreparedOdeOutput> {
        let c_z = self.latent_channels;
        let is_paired = prepared.pair_mode.is_paired();
        let eff_b = if is_paired { prepared.cond_batch * 2 } else { prepared.cond_batch };
        let [h, w] = prepared.hw;
        let (bx, cx, hx, wx) = x_in.dims4().map_err(|_| {
            OmniError::Invalid(format!(
                "OmniDynamicsCore::forward_prepared: x_in must be [{eff_b}, {c_z}, {h}, {w}], got {:?}",
                x_in.dims()
            ))
        })?;
        ensure_omni!(
            (bx, cx, hx, wx) == (eff_b, c_z, h, w),
            "OmniDynamicsCore::forward_prepared: x_in [{bx}, {cx}, {hx}, {wx}] != expected [{eff_b}, {c_z}, {h}, {w}]"
        );

        // Compute `ht(t_val)` on a `[1]` scalar tensor, add `hu` on `[1, C]`, then broadcast-add `ha`.
        let t_scaled = make_scaled_time_scalar(t_val, prepared.input_dtype, prepared.device)?;
        let te = self.cond_embed.time_emb.forward(&t_scaled)?;
        let te = match_dtype(&te, self.cond_embed.time_fc1.weight.dtype())?;
        let ht = self.cond_embed.time_fc2.forward(&self.cond_embed.time_fc1.forward(&te)?.gelu()?)?;
        let ht_hu = ht.add(&match_dtype(&prepared.hu, ht.dtype())?)?;
        let sum = ht_hu.add(&match_dtype(&prepared.ha, ht.dtype())?)?;
        let h_cond = self.cond_embed.out_fc1.forward(&sum)?.gelu()?;
        let base_cond = self.cond_embed.out_fc2.forward(&h_cond)?;
        let cond_eff = match prepared.pair_mode {
            OdePairMode::Antithetic => {
                let c1 = match &prepared.prior_cond {
                    Some(pc) => base_cond.add(&match_dtype(pc, base_cond.dtype())?)?,
                    None => base_cond,
                };
                Tensor::cat(&[c1.clone(), c1], 0)?
            }
            OdePairMode::Cfg | OdePairMode::Single => match &prepared.prior_cond {
                Some(pc) => add_broadcast_cfg(&base_cond, &match_dtype(pc, base_cond.dtype())?, is_paired)?,
                None => base_cond,
            },
        };

        // Hoisted `in_conv`: convolve only `x_in` (`c_z` channels) and add precomputed `ctx_feat`.
        let feat = match &prepared.hoisted_in_conv {
            Some((w_x, ctx_feat)) => {
                let in_p = self.in_conv.config().params();
                let x_feat = x_in.conv2d_with(w_x, None, &in_p)?;
                add_broadcast_cfg(&x_feat, &match_dtype(ctx_feat, x_feat.dtype())?, is_paired)?
            }
            None => {
                let ctx_cast = prepared.unhoisted_context.as_ref().expect("unhoisted_context present");
                let inp = Tensor::cat(&[x_in.clone(), ctx_cast.clone()], 1)?;
                self.in_conv.forward(&inp)?
            }
        };

        let enc = self.forward_trunk(
            feat,
            cond_eff,
            eff_b,
            h,
            w,
            prepared.memory.as_ref(),
            prepared.prior_spatial.as_ref(),
            prepared.pair_mode,
            return_memory,
            true,
            true,
        )?;
        let out_feat = self.decode_up_out_feat(&enc.d3, &enc.cond_eff, enc.skips)?;
        let (reward, done_logits) = if compute_reward_done {
            match &self.reward_done_head {
                Some(head) => {
                    let grounding = prepared.grounding.as_ref().map(ObjGrounding::Pooled);
                    match prepared.pair_mode {
                        OdePairMode::Cfg => {
                            let mid_c = enc.mid1.narrow(0, 0, prepared.cond_batch)?;
                            let out_c = out_feat.narrow(0, 0, prepared.cond_batch)?;
                            let cond_c = enc.cond_eff.narrow(0, 0, prepared.cond_batch)?;
                            let (r, d) = head.forward_with_grounding(&mid_c, &out_c, &cond_c, grounding)?;
                            (Some(r), Some(d))
                        }
                        OdePairMode::Antithetic => {
                            let eval_lane = |lane: usize| -> Result<(Tensor, Tensor)> {
                                let m = enc.mid1.narrow(0, lane, 1)?;
                                let o = out_feat.narrow(0, lane, 1)?;
                                let c = enc.cond_eff.narrow(0, lane, 1)?;
                                head.forward_with_grounding(&m, &o, &c, grounding)
                            };
                            let (r0, d0) = eval_lane(0)?;
                            let (r1, d1) = eval_lane(1)?;
                            (Some(trajectory_midpoint(&r0, &r1)?), Some(trajectory_midpoint(&d0, &d1)?))
                        }
                        OdePairMode::Single => {
                            let (r, d) =
                                head.forward_with_grounding(&enc.mid1, &out_feat, &enc.cond_eff, grounding)?;
                            (Some(r), Some(d))
                        }
                    }
                }
                None => (None, None),
            }
        } else {
            (None, None)
        };
        // Preserve per-lane split-K reduction order for the narrow output conv under antithetic pairing.
        let delta = if prepared.pair_mode == OdePairMode::Antithetic {
            let d0 = self.out_conv.forward(&out_feat.narrow(0, 0, 1)?)?;
            let d1 = self.out_conv.forward(&out_feat.narrow(0, 1, 1)?)?;
            Tensor::cat(&[d0, d1], 0)?
        } else {
            self.out_conv.forward(&out_feat)?
        };
        drop(out_feat);
        let velocity = decode_velocity_scalar(&delta, x_in, &prepared.scaled_c_last, t_val, is_paired)?;

        let memory_out = if return_memory {
            match enc.memory_out {
                Some(m) if prepared.pair_mode == OdePairMode::Cfg => {
                    Some(tight_leading_batch(&m, prepared.cond_batch)?)
                }
                other => other,
            }
        } else {
            None
        };
        let (d3_cond, cond_eff_cond) = if return_bottleneck {
            if prepared.pair_mode == OdePairMode::Cfg {
                (
                    Some(enc.d3.narrow(0, 0, prepared.cond_batch)?),
                    Some(enc.cond_eff.narrow(0, 0, prepared.cond_batch)?),
                )
            } else {
                (Some(enc.d3), Some(enc.cond_eff))
            }
        } else {
            (None, None)
        };
        Ok(PreparedOdeOutput { velocity, reward, done_logits, memory_out, d3_cond, cond_eff_cond })
    }
}

#[cfg(test)]
mod tests {
    use folo_core::rng::Rng;
    use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
    use folo_nn::Module;

    use super::OdePairMode;
    use crate::model::FoloOmniModel;
    use crate::model::dynamics::ObjGrounding;
    use crate::test_util::{assert_close, gpu, tiny_disc_cfg};

    #[test]
    fn prepared_ode_hoist_validation_and_parity_cpu_gpu_f32_amp_f16() {
        let mut rng = Rng::seed(901);
        let cfg = tiny_disc_cfg(3).with_memory_channels(8);
        let model = FoloOmniModel::new(cfg, &mut rng).unwrap();
        {
            let _ng = no_grad();
            for (n, p) in model.named_parameters() {
                if n.contains("spatial_proj.")
                    || n.contains("cond_fc2.")
                    || n.contains("out_conv.")
                    || n.contains("film.proj.")
                {
                    p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.015, &mut rng)).unwrap();
                }
            }
        }
        model.eval();

        let (ctx1, act1) = (Tensor::zeros([1, 6, 32, 32]), Tensor::from_slice(&[0u32, 1], [1, 2]).unwrap());
        assert!(
            model
                .dynamics
                .prepare_ode_cond(
                    &ctx1,
                    &act1,
                    0.0,
                    DType::F32,
                    Device::Cpu,
                    0,
                    OdePairMode::Single,
                    true,
                    None,
                    None,
                    None,
                    None
                )
                .is_err()
        );

        let (x_t, ctx, mem) = (
            Tensor::randn([2, 3, 32, 32], 0.0, 0.5, &mut rng),
            Tensor::randn([2, 6, 32, 32], 0.0, 0.4, &mut rng),
            Tensor::randn([2, 8, 4, 4], 0.0, 0.25, &mut rng),
        );
        let act = Tensor::from_slice(&[0u32, 2, 1, 3], [2, 2]).unwrap();
        let act_2b =
            Tensor::cat(&[act.clone(), Tensor::full_with([2, 2], 4.0, DType::U32, Device::Cpu).unwrap()], 0)
                .unwrap();
        let prior = model
            .prepare_object_prior(&model.extract_perception_context(&ctx).unwrap(), true)
            .unwrap()
            .unwrap();

        let check = |m: &FoloOmniModel, dev: Device, dt: DType, tol: f32, tag: &str, amp: bool| {
            let _ng = no_grad();
            let mv = |t: &Tensor| t.to_dtype(dt).unwrap().to_device(dev).unwrap();
            let (xd, cd, md, ad, a2d, psd, pcd, grd) = (
                mv(&x_t),
                mv(&ctx),
                mv(&mem),
                act.to_device(dev).unwrap(),
                act_2b.to_device(dev).unwrap(),
                mv(&prior.spatial),
                mv(&prior.cond),
                mv(prior.grounding.as_ref().unwrap()),
            );
            let is_f16 = dt == DType::F16 || amp;
            with_autocast(amp, || {
                for &tau_val in &[0.0f32, 0.15] {
                    for &is_cfg in &[false, true] {
                        let ea = if is_cfg { &a2d } else { &ad };
                        let prep = m
                            .dynamics
                            .prepare_ode_cond(
                                &cd,
                                ea,
                                tau_val,
                                dt,
                                dev,
                                2,
                                if is_cfg { OdePairMode::Cfg } else { OdePairMode::Single },
                                true,
                                Some(&md),
                                Some(&psd),
                                Some(&pcd),
                                Some(&grd),
                            )
                            .unwrap();
                        if amp {
                            assert!(
                                m.dynamics.in_conv.weight.has_f16_cache()
                                    && prep.prior_cond.as_ref().unwrap().dtype() == DType::F16
                                    && prep.scaled_c_last.dtype() == DType::F16
                            );
                        }
                        let dup = |t: &Tensor| {
                            if is_cfg { Tensor::cat(&[t.clone(), t.clone()], 0).unwrap() } else { t.clone() }
                        };
                        let (xi, cr, mr, psr, pcr) = (dup(&xd), dup(&cd), dup(&md), dup(&psd), dup(&pcd));
                        let eff_b = if is_cfg { 4 } else { 2 };
                        let taur = Tensor::full_with([eff_b], tau_val as f64, dt, dev).unwrap();
                        for &t_val in &[0.0f32, 1.0 / 3.0, 1.0] {
                            let got =
                                m.dynamics.forward_prepared(&xi, &prep, t_val, true, true, true).unwrap();
                            let tr = Tensor::full_with([eff_b], t_val as f64, dt, dev).unwrap();
                            let (wv, wr, wd, wm, wd3, wc) = if is_cfg {
                                let o = m
                                    .dynamics
                                    .forward_cfg_batched(
                                        &xi,
                                        &cr,
                                        &tr,
                                        &taur,
                                        ea,
                                        Some(&mr),
                                        Some(&psr),
                                        Some(&pcr),
                                        Some(ObjGrounding::Pooled(&grd)),
                                        2,
                                        true,
                                        true,
                                        true,
                                    )
                                    .unwrap();
                                (
                                    o.velocity_2b,
                                    o.reward,
                                    o.done_logits,
                                    o.memory_out,
                                    o.d3_cond,
                                    o.cond_eff_cond,
                                )
                            } else {
                                let o = m
                                    .dynamics
                                    .forward_inner(
                                        &xi,
                                        &cr,
                                        &tr,
                                        &taur,
                                        ea,
                                        Some(&mr),
                                        Some(&psr),
                                        Some(&pcr),
                                        Some(ObjGrounding::Pooled(&grd)),
                                        true,
                                    )
                                    .unwrap();
                                (
                                    o.velocity,
                                    o.reward,
                                    o.done_logits,
                                    o.memory_out,
                                    Some(o.d3),
                                    Some(o.cond_eff),
                                )
                            };
                            let rtol = if is_f16 { tol } else { 0.0 };
                            let sc = (1.0 - t_val).max(0.05);
                            assert_close(
                                &got.velocity.mul_scalar(sc).unwrap(),
                                &wv.mul_scalar(sc).unwrap(),
                                tol,
                                rtol,
                                tag,
                            );
                            for (a, b, t) in [
                                (&got.reward, &wr, tol),
                                (&got.done_logits, &wd, tol),
                                (&got.memory_out, &wm, tol),
                                (&got.d3_cond, &wd3, if is_f16 { 1e-2 } else { tol }),
                                (&got.cond_eff_cond, &wc, tol),
                            ] {
                                assert_close(a.as_ref().unwrap(), b.as_ref().unwrap(), t, rtol, tag);
                            }
                        }
                    }
                }
            });
        };

        check(&model, Device::Cpu, DType::F32, 1e-5, "cpu_f32", false);
        let Some(dev) = gpu() else { return };
        let mut gm32 = model.clone_weights().unwrap();
        gm32.to_device(dev).unwrap();
        gm32.eval();
        check(&gm32, dev, DType::F32, 1e-5, "gpu_f32", false);
        if folo_gpu::context_for(dev).is_some_and(|c| c.caps().shader_f16) {
            check(&gm32, dev, DType::F32, 2e-3, "gpu_amp", true);
            let mut gm16 = model.clone_weights().unwrap();
            gm16.to_dtype(DType::F16).unwrap();
            gm16.to_device(dev).unwrap();
            gm16.eval();
            check(&gm16, dev, DType::F16, 2e-3, "gpu_f16", false);
        }
    }
}

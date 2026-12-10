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

use super::super::ops::match_dtype;
use super::{ObjGrounding, OmniDynamicsCore};
use crate::error::{OmniError, Result};

/// Scale factor matching `folo_world::CondEmbed` (`TIME_SCALE = 1000.0`).
const TIME_SCALE: f32 = 1000.0;

/// ODE-invariant conditioning, context projection, and `x1`-residual anchor state precomputed ONCE
/// before the multi-step ODE loop in [`crate::engine::sampler`].
pub(crate) struct PreparedOdeCond {
    pub(crate) cond_batch: usize,
    pub(crate) hw: [usize; 2],
    pub(crate) is_cfg: bool,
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
    /// Precompute all ODE-invariant conditioning and context tensors ONCE before the ODE loop.
    ///
    /// When `is_cfg == true`, `action` must already be the `[2 * cond_batch, ...]` `[cond; uncond]`
    /// pair while `context`, `memory`, `prior_spatial`, `prior_cond`, and `grounding` remain at
    /// batch `cond_batch` (eliminating `context_2b`, `prior_spatial_2b`, `prior_cond_2b`, and
    /// halving `context` convolution MACs!).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_ode_cond(
        &self,
        context: &Tensor,
        action: &Tensor,
        tau_val: f32,
        input_dtype: DType,
        device: Device,
        cond_batch: usize,
        is_cfg: bool,
        hoist_in_conv: bool,
        memory: Option<&Tensor>,
        prior_spatial: Option<&Tensor>,
        prior_cond: Option<&Tensor>,
        grounding: Option<&Tensor>,
    ) -> Result<PreparedOdeCond> {
        if cond_batch == 0 {
            return Err(OmniError::Invalid(
                "OmniDynamicsCore::prepare_ode_cond: cond_batch must be > 0".into(),
            ));
        }
        let c_z = self.latent_channels;
        let expected_cc = c_z * self.context_len;
        let (bc, cc, h, w) = context.dims4().map_err(|_| {
            OmniError::Invalid(format!(
                "OmniDynamicsCore::prepare_ode_cond: context must be [B, {expected_cc}, H, W], got {:?}",
                context.dims()
            ))
        })?;
        if bc != cond_batch || cc != expected_cc {
            return Err(OmniError::Invalid(format!(
                "OmniDynamicsCore::prepare_ode_cond: context shape [{bc}, {cc}, {h}, {w}] != [{cond_batch}, {expected_cc}, {h}, {w}]"
            )));
        }
        if h < 8 || w < 8 || !h.is_multiple_of(8) || !w.is_multiple_of(8) {
            return Err(OmniError::Invalid(format!(
                "OmniDynamicsCore::prepare_ode_cond: spatial size {h}x{w} must be >= 8 and divisible by 8"
            )));
        }
        if self.spatial_memory.is_none() && memory.is_some() {
            return Err(OmniError::Invalid(
                "OmniDynamicsCore: received memory tensor for stateless model (memory_channels = 0)".into(),
            ));
        }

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

        // 2. Validate & prepare Vision -> World priors (kept at batch `cond_batch` even under CFG!).
        let cond_dim = ha.dims()[1];
        let prior_cond = match prior_cond {
            Some(pc) => {
                if pc.dims() != [cond_batch, cond_dim] {
                    return Err(OmniError::Invalid(format!(
                        "OmniDynamicsCore: prior_cond shape {:?} does not match conditioning [{cond_batch}, {cond_dim}]",
                        pc.dims()
                    )));
                }
                let pc_c = match_dtype(pc, hu.dtype())?;
                Some(if is_cfg { pc_c.contiguous()? } else { pc_c })
            }
            None => None,
        };
        let prior_spatial = match prior_spatial {
            Some(ps) => Some(if is_cfg { ps.contiguous()? } else { ps.clone() }),
            None => None,
        };
        let memory = match memory {
            Some(m) if is_cfg => Some(Tensor::cat(&[m.clone(), m.clone()], 0)?),
            Some(m) => Some(m.clone()),
            None => None,
        };

        // 3. Hoist `in_conv` context branch (`conv3x3(context, W_ctx, bias)`) when reused across
        //    multiple ODE evaluations or both CFG halves, caching contiguous `W_x` once.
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
            let unhoisted = if is_cfg { Tensor::cat(&[ctx_cast.clone(), ctx_cast], 0)? } else { ctx_cast };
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
            if is_cfg { c_last_c.contiguous()? } else { c_last_c }
        } else {
            c_last_c.mul_scalar(1.0 - tau_val)?
        };

        Ok(PreparedOdeCond {
            cond_batch,
            hw: [h, w],
            is_cfg,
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
        let eff_b = if prepared.is_cfg { prepared.cond_batch * 2 } else { prepared.cond_batch };
        let [h, w] = prepared.hw;
        let (bx, cx, hx, wx) = x_in.dims4().map_err(|_| {
            OmniError::Invalid(format!(
                "OmniDynamicsCore::forward_prepared: x_in must be [{eff_b}, {c_z}, {h}, {w}], got {:?}",
                x_in.dims()
            ))
        })?;
        if (bx, cx, hx, wx) != (eff_b, c_z, h, w) {
            return Err(OmniError::Invalid(format!(
                "OmniDynamicsCore::forward_prepared: x_in [{bx}, {cx}, {hx}, {wx}] != expected [{eff_b}, {c_z}, {h}, {w}]"
            )));
        }

        // Compute `ht(t_val)` on a `[1]` scalar tensor, add `hu` on `[1, C]`, then broadcast-add `ha`.
        let t_scaled = make_scaled_time_scalar(t_val, prepared.input_dtype, prepared.device)?;
        let te = self.cond_embed.time_emb.forward(&t_scaled)?;
        let te = match_dtype(&te, self.cond_embed.time_fc1.weight.dtype())?;
        let ht = self.cond_embed.time_fc2.forward(&self.cond_embed.time_fc1.forward(&te)?.gelu()?)?;
        let ht_hu = ht.add(&match_dtype(&prepared.hu, ht.dtype())?)?;
        let sum = ht_hu.add(&match_dtype(&prepared.ha, ht.dtype())?)?;
        let h_cond = self.cond_embed.out_fc1.forward(&sum)?.gelu()?;
        let base_cond = self.cond_embed.out_fc2.forward(&h_cond)?;
        let cond_eff = match &prepared.prior_cond {
            Some(pc) => add_broadcast_cfg(&base_cond, &match_dtype(pc, base_cond.dtype())?, prepared.is_cfg)?,
            None => base_cond,
        };

        // Hoisted `in_conv`: convolve only `x_in` (`c_z` channels) and add precomputed `ctx_feat`.
        let feat = match &prepared.hoisted_in_conv {
            Some((w_x, ctx_feat)) => {
                let in_p = self.in_conv.config().params();
                let x_feat = x_in.conv2d_with(w_x, None, &in_p)?;
                add_broadcast_cfg(&x_feat, &match_dtype(ctx_feat, x_feat.dtype())?, prepared.is_cfg)?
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
            prepared.is_cfg,
            true,
            true,
        )?;
        let out_feat = self.decode_up_out_feat(&enc.d3, &enc.cond_eff, enc.skips)?;
        let (reward, done_logits) = if compute_reward_done {
            match &self.reward_done_head {
                Some(head) => {
                    let grounding = prepared.grounding.as_ref().map(ObjGrounding::Pooled);
                    if prepared.is_cfg {
                        let mid_c = enc.mid1.narrow(0, 0, prepared.cond_batch)?;
                        let out_c = out_feat.narrow(0, 0, prepared.cond_batch)?;
                        let cond_c = enc.cond_eff.narrow(0, 0, prepared.cond_batch)?;
                        let (r, d) = head.forward_with_grounding(&mid_c, &out_c, &cond_c, grounding)?;
                        (Some(r), Some(d))
                    } else {
                        let (r, d) =
                            head.forward_with_grounding(&enc.mid1, &out_feat, &enc.cond_eff, grounding)?;
                        (Some(r), Some(d))
                    }
                }
                None => (None, None),
            }
        } else {
            (None, None)
        };
        let delta = self.out_conv.forward(&out_feat)?;
        drop(out_feat);
        let velocity = decode_velocity_scalar(&delta, x_in, &prepared.scaled_c_last, t_val, prepared.is_cfg)?;

        let memory_out = if return_memory {
            match enc.memory_out {
                Some(m) if prepared.is_cfg => Some(tight_leading_batch(&m, prepared.cond_batch)?),
                other => other,
            }
        } else {
            None
        };
        let (d3_cond, cond_eff_cond) = if return_bottleneck {
            if prepared.is_cfg {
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
    use folo_world::WorldActionConfig;

    use crate::config::{OmniModelConfig, OmniScale};
    use crate::model::FoloOmniModel;
    use crate::model::dynamics::ObjGrounding;

    fn gpu() -> Option<Device> {
        let ctx = folo_gpu::GpuContext::shared().ok()?;
        if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
            return None;
        }
        folo_gpu::init().ok()
    }

    fn assert_close_f16_or_f32(got: &Tensor, want: &Tensor, atol: f32, rtol: f32, label: &str) {
        assert_eq!(got.dims(), want.dims(), "{label}: shape mismatch: {:?} vs {:?}", got.dims(), want.dims());
        let gv = got.to_dtype(DType::F32).unwrap().to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
        let wv = want.to_dtype(DType::F32).unwrap().to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
        for (i, (&a, &b)) in gv.iter().zip(&wv).enumerate() {
            assert!(
                (a - b).abs() <= atol + rtol * b.abs(),
                "{label}[{i}]: got {a}, want {b} (atol={atol}, rtol={rtol})"
            );
        }
    }

    fn make_model(action: WorldActionConfig, seed: u64) -> FoloOmniModel {
        let mut rng = Rng::seed(seed);
        let cfg = OmniModelConfig::new(OmniScale::TinyTest, [32, 32], 3, 2, action).with_memory_channels(8);
        let m = FoloOmniModel::new(cfg, &mut rng).unwrap();
        {
            let _ng = no_grad();
            for (name, p) in m.named_parameters() {
                if name.contains("spatial_proj.")
                    || name.contains("cond_fc2.")
                    || name.contains("out_conv.")
                    || name.contains("film.proj.")
                {
                    p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.015, &mut rng)).unwrap();
                }
            }
        }
        m.eval();
        m
    }

    #[test]
    fn prepare_ode_cond_rejects_zero_cond_batch() {
        let model = make_model(WorldActionConfig::Discrete { num_actions: 4 }, 900);
        let _ng = no_grad();
        let ctx = Tensor::zeros([1, 6, 32, 32]);
        let act = Tensor::from_slice(&[0u32, 1], [1, 2]).unwrap();
        let err = model
            .dynamics
            .prepare_ode_cond(
                &ctx,
                &act,
                0.0,
                DType::F32,
                Device::Cpu,
                0,
                false,
                true,
                None,
                None,
                None,
                None,
            )
            .err()
            .expect("cond_batch == 0 must be rejected");
        assert!(err.to_string().contains("cond_batch"), "unexpected error: {err}");
    }

    #[test]
    fn prepared_ode_hoist_in_conv_parity_cpu_and_gpu_f32_f16() {
        let model = make_model(WorldActionConfig::Discrete { num_actions: 4 }, 901);
        let mut rng = Rng::seed(902);
        let x_t = Tensor::randn([2, 3, 32, 32], 0.0, 0.5, &mut rng);
        let ctx = Tensor::randn([2, 6, 32, 32], 0.0, 0.4, &mut rng);
        let mem = Tensor::randn([2, 8, 4, 4], 0.0, 0.25, &mut rng);
        let act = Tensor::from_slice(&[0u32, 2, 1, 3], [2, 2]).unwrap();
        let null_act = Tensor::full_with([2, 2], 4.0, DType::U32, Device::Cpu).unwrap();
        let act_2b = Tensor::cat(&[act.clone(), null_act], 0).unwrap();

        let pctx = model.extract_perception_context(&ctx).unwrap();
        let prior = model.prepare_object_prior(&pctx, true).unwrap().unwrap();
        assert!(
            prior.spatial.to_vec::<f32>().unwrap().iter().any(|v| v.abs() > 1e-6),
            "perturbed spatial_proj must yield non-zero prior_spatial"
        );
        assert!(
            prior.cond.to_vec::<f32>().unwrap().iter().any(|v| v.abs() > 1e-6),
            "perturbed cond_fc2 must yield non-zero prior_cond"
        );

        let check_on = |m: &FoloOmniModel, dev: Device, dt: DType, tol: f32, tag: &str, amp_f16: bool| {
            let _ng = no_grad();
            let x_d = x_t.to_dtype(dt).unwrap().to_device(dev).unwrap();
            let ctx_d = ctx.to_dtype(dt).unwrap().to_device(dev).unwrap();
            let mem_d = mem.to_dtype(dt).unwrap().to_device(dev).unwrap();
            let act_d = act.to_device(dev).unwrap();
            let act_2b_d = act_2b.to_device(dev).unwrap();
            let ps_d = prior.spatial.to_dtype(dt).unwrap().to_device(dev).unwrap();
            let pc_d = prior.cond.to_dtype(dt).unwrap().to_device(dev).unwrap();
            let gr_d = prior.grounding.as_ref().unwrap().to_dtype(dt).unwrap().to_device(dev).unwrap();
            let is_f16_path = dt == DType::F16 || amp_f16;

            with_autocast(amp_f16, || {
                for &tau_val in &[0.0f32, 0.15f32] {
                    for &is_cfg in &[false, true] {
                        let eff_act = if is_cfg { &act_2b_d } else { &act_d };
                        let prepared = m
                            .dynamics
                            .prepare_ode_cond(
                                &ctx_d,
                                eff_act,
                                tau_val,
                                dt,
                                dev,
                                2,
                                is_cfg,
                                true,
                                Some(&mem_d),
                                Some(&ps_d),
                                Some(&pc_d),
                                Some(&gr_d),
                            )
                            .unwrap();
                        if amp_f16 {
                            assert!(
                                m.dynamics.in_conv.weight.has_f16_cache(),
                                "{tag}: in_conv.weight must populate F16 shadow cache before slicing"
                            );
                            assert_eq!(
                                prepared.prior_cond.as_ref().unwrap().dtype(),
                                DType::F16,
                                "{tag}: prior_cond must stay F16 under GPU autocast"
                            );
                            assert_eq!(
                                prepared.scaled_c_last.dtype(),
                                DType::F16,
                                "{tag}: scaled_c_last must stay F16 under GPU autocast"
                            );
                        }
                        let x_in = if is_cfg {
                            Tensor::cat(&[x_d.clone(), x_d.clone()], 0).unwrap()
                        } else {
                            x_d.clone()
                        };
                        let eff_b = if is_cfg { 4 } else { 2 };
                        let ctx_ref = if is_cfg {
                            Tensor::cat(&[ctx_d.clone(), ctx_d.clone()], 0).unwrap()
                        } else {
                            ctx_d.clone()
                        };
                        let mem_ref = if is_cfg {
                            Tensor::cat(&[mem_d.clone(), mem_d.clone()], 0).unwrap()
                        } else {
                            mem_d.clone()
                        };
                        let ps_ref = if is_cfg {
                            Tensor::cat(&[ps_d.clone(), ps_d.clone()], 0).unwrap()
                        } else {
                            ps_d.clone()
                        };
                        let pc_ref = if is_cfg {
                            Tensor::cat(&[pc_d.clone(), pc_d.clone()], 0).unwrap()
                        } else {
                            pc_d.clone()
                        };
                        let tau_ref = Tensor::full_with([eff_b], tau_val as f64, dt, dev).unwrap();

                        for &t_val in &[0.0f32, 0.25, 1.0 / 3.0, 0.75, 1.0] {
                            let got = m
                                .dynamics
                                .forward_prepared(&x_in, &prepared, t_val, true, true, true)
                                .unwrap();
                            let t_ref = Tensor::full_with([eff_b], t_val as f64, dt, dev).unwrap();
                            let (want_vel, want_rew, want_done, want_mem, want_d3, want_cond_eff) = if is_cfg
                            {
                                let cfg_out = m
                                    .dynamics
                                    .forward_cfg_batched(
                                        &x_in,
                                        &ctx_ref,
                                        &t_ref,
                                        &tau_ref,
                                        eff_act,
                                        Some(&mem_ref),
                                        Some(&ps_ref),
                                        Some(&pc_ref),
                                        Some(ObjGrounding::Pooled(&gr_d)),
                                        2,
                                        true,
                                        true,
                                        true,
                                    )
                                    .unwrap();
                                (
                                    cfg_out.velocity_2b,
                                    cfg_out.reward,
                                    cfg_out.done_logits,
                                    cfg_out.memory_out,
                                    cfg_out.d3_cond,
                                    cfg_out.cond_eff_cond,
                                )
                            } else {
                                let out = m
                                    .dynamics
                                    .forward_inner(
                                        &x_in,
                                        &ctx_ref,
                                        &t_ref,
                                        &tau_ref,
                                        eff_act,
                                        Some(&mem_ref),
                                        Some(&ps_ref),
                                        Some(&pc_ref),
                                        Some(ObjGrounding::Pooled(&gr_d)),
                                        true,
                                    )
                                    .unwrap();
                                (
                                    out.velocity,
                                    out.reward,
                                    out.done_logits,
                                    out.memory_out,
                                    Some(out.d3),
                                    Some(out.cond_eff),
                                )
                            };
                            let rtol = if is_f16_path { tol } else { 0.0 };
                            let scale = (1.0f32 - t_val).max(0.05);
                            let got_dx = got.velocity.mul_scalar(scale).unwrap();
                            let want_dx = want_vel.mul_scalar(scale).unwrap();
                            assert_close_f16_or_f32(
                                &got_dx,
                                &want_dx,
                                tol,
                                rtol,
                                &format!("{tag} tau={tau_val} cfg={is_cfg} t={t_val} dx"),
                            );
                            assert_close_f16_or_f32(
                                &got.velocity,
                                &want_vel,
                                tol / scale,
                                tol,
                                &format!("{tag} tau={tau_val} cfg={is_cfg} t={t_val} vel"),
                            );
                            assert_close_f16_or_f32(
                                got.reward.as_ref().unwrap(),
                                want_rew.as_ref().unwrap(),
                                tol,
                                rtol,
                                &format!("{tag} tau={tau_val} cfg={is_cfg} t={t_val} rew"),
                            );
                            assert_close_f16_or_f32(
                                got.done_logits.as_ref().unwrap(),
                                want_done.as_ref().unwrap(),
                                tol,
                                rtol,
                                &format!("{tag} tau={tau_val} cfg={is_cfg} t={t_val} done"),
                            );
                            assert_close_f16_or_f32(
                                got.memory_out.as_ref().unwrap(),
                                want_mem.as_ref().unwrap(),
                                tol,
                                rtol,
                                &format!("{tag} tau={tau_val} cfg={is_cfg} t={t_val} mem"),
                            );
                            let d3_atol = if is_f16_path { 1e-2 } else { tol };
                            assert_close_f16_or_f32(
                                got.d3_cond.as_ref().unwrap(),
                                want_d3.as_ref().unwrap(),
                                d3_atol,
                                rtol,
                                &format!("{tag} tau={tau_val} cfg={is_cfg} t={t_val} d3_cond"),
                            );
                            if is_f16_path {
                                let g_d3 = got
                                    .d3_cond
                                    .as_ref()
                                    .unwrap()
                                    .to_dtype(DType::F32)
                                    .unwrap()
                                    .to_device(Device::Cpu)
                                    .unwrap()
                                    .to_vec::<f32>()
                                    .unwrap();
                                let w_d3 = want_d3
                                    .as_ref()
                                    .unwrap()
                                    .to_dtype(DType::F32)
                                    .unwrap()
                                    .to_device(Device::Cpu)
                                    .unwrap()
                                    .to_vec::<f32>()
                                    .unwrap();
                                let mean_d3 =
                                    g_d3.iter().zip(&w_d3).map(|(&a, &b)| (a - b).abs() as f64).sum::<f64>()
                                        / g_d3.len().max(1) as f64;
                                assert!(
                                    mean_d3 < tol as f64,
                                    "{tag} tau={tau_val} cfg={is_cfg} t={t_val} d3_cond mean_abs={mean_d3:.4e} >= {tol:.4e}"
                                );
                            }
                            assert_close_f16_or_f32(
                                got.cond_eff_cond.as_ref().unwrap(),
                                want_cond_eff.as_ref().unwrap(),
                                tol,
                                rtol,
                                &format!("{tag} tau={tau_val} cfg={is_cfg} t={t_val} cond_eff_cond"),
                            );
                        }
                    }
                }
            });
        };

        check_on(&model, Device::Cpu, DType::F32, 1e-5, "cpu_f32", false);

        let Some(dev) = gpu() else { return };
        let mut gm32 = model.clone_weights().unwrap();
        gm32.to_device(dev).unwrap();
        gm32.eval();
        check_on(&gm32, dev, DType::F32, 1e-5, "gpu_f32", false);

        if folo_gpu::context_for(dev).is_some_and(|c| c.caps().shader_f16) {
            check_on(&gm32, dev, DType::F32, 2e-3, "gpu_amp_f16", true);

            let mut gm16 = model.clone_weights().unwrap();
            gm16.to_dtype(DType::F16).unwrap();
            gm16.to_device(dev).unwrap();
            gm16.eval();
            check_on(&gm16, dev, DType::F16, 2e-3, "gpu_f16", false);
        }
    }
}

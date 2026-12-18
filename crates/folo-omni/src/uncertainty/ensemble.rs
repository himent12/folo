//! Multi-sample batched Rectified Flow ensemble sampling (`sample_next_frame_omni_ensemble`)
//! computing epistemic dispersion over frames/latents, [`FuturePyramid`] features, rewards,
//! predictive terminal entropy, and BALD mutual information.

use folo_core::rng::Rng;
use folo_core::{DType, Device, Tensor};
use folo_world::{SampleConfig, symexp_f32};

use crate::engine::helpers::{check_wasm_gpu_readback, done_prob_from_logits, tile_batch};
use crate::engine::sampler::sample_next_frame_omni_prepared_opts;
use crate::engine::{OmniModel, cast_dtype};
use crate::error::{OmniError, Result, ensure_omni};
use crate::model::{FuturePyramid, OmniPerceptionContext, PreparedObjectPrior};

use super::PredictiveUncertainty;
use super::calibration::binary_entropy_f64;

/// Output of a K-member batched Rectified Flow ensemble pass from [`sample_next_frame_omni_ensemble`].
#[derive(Debug, Clone)]
pub struct OmniEnsembleOutput {
    /// Batched sampled next frames/latents `[B * K, C_z, H_op, W_op]` (grouped by `[B, K]`).
    pub frames: Tensor,
    /// Mean predicted frame/latent `[B, C_z, H_op, W_op]` averaged across the `K` ensemble members.
    pub mean_frame: Tensor,
    /// Optional batched [`FuturePyramid`] across all `B * K` samples when `emit_future == true`.
    pub future_pyramids: Option<FuturePyramid>,
    /// Optional mean [`FuturePyramid`] averaged across the `K` ensemble members `[B, C_l, H_l, W_l]`.
    pub mean_future_pyramid: Option<FuturePyramid>,
    /// Optional updated recurrent spatial memory averaged across `K` members `[B, C_mem, H_op/8, W_op/8]`.
    pub memory: Option<Tensor>,
    /// Number of ensemble trajectories `K >= 1`.
    pub num_samples: usize,
    /// Mean per-element standard deviation of `frames` across the `K` ensemble members.
    pub flow_dispersion: f32,
    /// Optional mean per-element standard deviation across `FuturePyramid` levels (`{f3, f4, f5}`).
    pub future_feat_dispersion: Option<f32>,
    /// Optional mean predicted scalar reward (symexp space) across `K` members.
    pub reward_mean: Option<f32>,
    /// Optional standard deviation of predicted scalar rewards across `K` members.
    pub reward_std: Option<f32>,
    /// Optional mean predicted terminal probability `p_bar = (1/K) sum_k p^(k)` in `[0.0, 1.0]`.
    pub done_prob_mean: Option<f32>,
    /// Optional predictive Shannon entropy `H(p_bar)` in nats (`>= 0.0`).
    pub done_entropy: Option<f32>,
    /// Optional BALD mutual information `I = H(p_bar) - (1/K) sum_k H(p^(k)) >= 0.0` in nats.
    pub done_bald_mi: Option<f32>,
}

impl OmniEnsembleOutput {
    /// Convert ensemble dispersion and BALD statistics into a [`PredictiveUncertainty`] summary.
    pub fn to_uncertainty(&self) -> PredictiveUncertainty {
        let disp = self.flow_dispersion + self.future_feat_dispersion.unwrap_or(0.0);
        let reliability = if disp.is_finite() { (1.0 / (1.0 + disp.max(0.0))).clamp(0.0, 1.0) } else { 0.0 };
        PredictiveUncertainty {
            surprise_l1: 0.0,
            surprise_rel: 0.0,
            level_surprise: [0.0; 3],
            obs_energy_ratio: 1.0,
            gate_mean: [0.0; 3],
            flow_dispersion: Some(self.flow_dispersion),
            future_feat_dispersion: self.future_feat_dispersion,
            reward_std: self.reward_std,
            done_entropy: self.done_entropy,
            done_bald_mi: self.done_bald_mi,
            reliability,
            abstained_prior: false,
            ood_flagged: false,
        }
    }
}

/// Compute `(mean_prob, predictive_entropy, bald_mi)` in nats for a non-empty slice of ensemble
/// Bernoulli probabilities `p^(1)..p^(K) in [0, 1]`.
///
/// By concavity of Shannon entropy (Jensen's inequality), `bald_mi = H(p_bar) - mean_k H(p^(k)) >= 0`.
pub fn binary_entropy_and_bald_mi(probs: &[f32]) -> Result<(f32, f32, f32)> {
    ensure_omni!(!probs.is_empty(), "binary_entropy_and_bald_mi: probs must be non-empty");
    let mut sum_p = 0.0f64;
    let mut sum_h = 0.0f64;
    for &p in probs {
        ensure_omni!(
            p.is_finite() && (0.0..=1.0).contains(&p),
            "binary_entropy_and_bald_mi: probability must be finite in [0, 1], got {p}"
        );
        let pf = f64::from(p);
        sum_p += pf;
        sum_h += binary_entropy_f64(pf);
    }
    let inv_k = 1.0 / probs.len() as f64;
    let p_bar = (sum_p * inv_k).clamp(0.0, 1.0);
    let h_pred = binary_entropy_f64(p_bar);
    let h_exp = sum_h * inv_k;
    let bald_mi = (h_pred - h_exp).max(0.0);
    Ok((p_bar as f32, h_pred as f32, bald_mi as f32))
}

/// Repeat each batch row `k` times along dim 0 (`[B, ...] -> [B * K, ...]`, grouped as `[B, K, ...]`).
fn repeat_interleave_batch(t: &Tensor, batch: usize, k: usize, name: &str) -> Result<Tensor> {
    let leading = t.dims().first().copied().unwrap_or(0);
    ensure_omni!(
        leading == batch,
        "sample_next_frame_omni_ensemble: {name} leading dim {leading} != context batch {batch}"
    );
    if k == 1 {
        return Ok(t.clone());
    }
    if batch == 1 {
        return tile_batch(t, k);
    }
    let mut chunks = Vec::with_capacity(batch);
    for bi in 0..batch {
        let row = t.narrow(0, bi, 1)?;
        chunks.push(tile_batch(&row, k)?);
    }
    let refs: Vec<&Tensor> = chunks.iter().collect();
    Ok(Tensor::cat(&refs, 0)?)
}

/// Compute `(mean_tensor [B, C, H, W], mean_std_scalar)` across `K` ensemble members in `F32`,
/// shifting relative to member 0 so identical members at any `K` (e.g. `K = 3`) yield exact `0.0`.
fn ensemble_mean_and_dispersion_4d(t: &Tensor, b: usize, k: usize) -> Result<(Tensor, f32)> {
    let (bk, c, h, w) = t.dims4()?;
    ensure_omni!(bk == b * k, "ensemble_mean_and_dispersion_4d: expected batch {}, got {bk}", b * k);
    if k == 1 {
        return Ok((t.clone(), 0.0));
    }
    let orig_dt = t.dtype();
    let f32_t = cast_dtype(t.clone(), DType::F32)?.reshape([b, k, c, h, w])?;
    let m0 = f32_t.narrow(1, 0, 1)?;
    let shifted = f32_t.sub(&m0)?;
    let delta_mean = shifted.mean(1, false)?;
    let mean_t = m0.squeeze(1)?.add(&delta_mean)?;
    let centered = shifted.sub(&delta_mean.unsqueeze(1)?)?;
    let var_t = centered.square()?.mean(1, false)?;
    let disp_t = var_t.maximum_scalar(0.0)?.sqrt()?.mean_all()?;
    let disp = disp_t.to_device(Device::Cpu)?.to_vec::<f32>()?[0];
    Ok((cast_dtype(mean_t, orig_dt)?, disp))
}

fn ensemble_mean_only_4d(t: &Tensor, b: usize, k: usize) -> Result<Tensor> {
    let (bk, c, h, w) = t.dims4()?;
    ensure_omni!(bk == b * k, "ensemble_mean_only_4d: expected batch {}, got {bk}", b * k);
    if k == 1 {
        return Ok(t.clone());
    }
    let orig_dt = t.dtype();
    let mean_t = cast_dtype(t.clone(), DType::F32)?.reshape([b, k, c, h, w])?.mean(1, false)?;
    cast_dtype(mean_t, orig_dt)
}

/// Run `num_samples` (`K >= 1`) Rectified Flow trajectories in a single batched `[B * K, ...]`
/// dynamics pass, extracting [`OmniPerceptionContext`] **ONCE** at batch size `B` and tiling
/// the prepared [`PreparedObjectPrior`] to `B * K`.
///
/// - With `cfg.deterministic_init == true`, all `K` members start from `z0 = 0`, producing
///   identical trajectories and exact `0.0` dispersion.
/// - With `cfg.deterministic_init == false`, `K` independent `z0 ~ N(0, I)` trajectories are
///   seeded deterministically from `seed`, yielding latent dispersion, `FuturePyramid` dispersion,
///   reward std, predictive terminal entropy, and BALD mutual information.
#[allow(clippy::too_many_arguments)]
pub fn sample_next_frame_omni_ensemble<M: OmniModel + ?Sized>(
    model: &M,
    context: &Tensor,
    action: &Tensor,
    memory: Option<&Tensor>,
    cached_ctx: Option<&OmniPerceptionContext>,
    cfg: &SampleConfig,
    num_samples: usize,
    seed: u64,
    emit_future: bool,
) -> Result<OmniEnsembleOutput> {
    ensure_omni!(num_samples >= 1, "sample_next_frame_omni_ensemble: num_samples must be >= 1");
    cfg.validate()?;

    let omni = model.omni_model();
    let codec = model.codec();
    let world_cfg = model.config();
    let c_z = codec.latent_channels();
    let expected_ctx_c = c_z * world_cfg.context_len;
    let (b, cc, h, w) = context.dims4().map_err(|_| {
        OmniError::Invalid(format!(
            "sample_next_frame_omni_ensemble: context must be [B, {expected_ctx_c}, H, W], got {:?}",
            context.dims()
        ))
    })?;
    ensure_omni!(
        b >= 1 && cc == expected_ctx_c,
        "sample_next_frame_omni_ensemble: expected [B>=1, {expected_ctx_c}, H, W], got [{b}, {cc}, {h}, {w}]"
    );
    let device = context.device();
    let dtype = context.dtype();
    check_wasm_gpu_readback(device, "sample_next_frame_omni_ensemble")?;

    let want_rd = omni.dynamics.has_reward_done();

    // Extract (and, when `bridge_loops > 1`, causally refine) perception context ONCE for batch
    // size B, then tile prepared prior to B * K.
    let tiled_prior = if omni.object_prior.is_some() {
        let owned_ctx;
        let base_ctx = match cached_ctx {
            Some(c) => c,
            None => {
                owned_ctx = omni.extract_perception_context(context)?;
                &owned_ctx
            }
        };
        let refined = if omni.config().bridge_loops > 1 {
            let tau_val = if cfg.context_noise_level == 0.0 { 0.0 } else { cfg.context_noise_level };
            let tau_b = Tensor::full_with([b], tau_val as f64, dtype, device)?;
            crate::model::bridge::refine_ctx_for_dynamics(omni, base_ctx, context, &tau_b, action, memory)?
        } else {
            None
        };
        let prior_b = omni.prepare_object_prior(refined.as_ref().unwrap_or(base_ctx), want_rd)?;
        prior_b
            .map(|p| -> Result<PreparedObjectPrior> {
                Ok(PreparedObjectPrior {
                    spatial: repeat_interleave_batch(&p.spatial, b, num_samples, "prior.spatial")?,
                    cond: repeat_interleave_batch(&p.cond, b, num_samples, "prior.cond")?,
                    grounding: p
                        .grounding
                        .as_ref()
                        .map(|g| repeat_interleave_batch(g, b, num_samples, "prior.grounding"))
                        .transpose()?,
                })
            })
            .transpose()?
    } else {
        None
    };

    let ctx_bk = repeat_interleave_batch(context, b, num_samples, "context")?;
    let act_bk = repeat_interleave_batch(action, b, num_samples, "action")?;
    let mem_bk = memory.map(|m| repeat_interleave_batch(m, b, num_samples, "memory")).transpose()?;

    let bk = b * num_samples;
    let z0 = if cfg.deterministic_init {
        Tensor::zeros_with([bk, c_z, h, w], dtype, device)?
    } else {
        let mut rng = Rng::seed(seed);
        Tensor::randn_on([bk, c_z, h, w], 0.0, 1.0, dtype, device, &mut rng)?
    };

    let sampled = sample_next_frame_omni_prepared_opts(
        model,
        &ctx_bk,
        &act_bk,
        &z0,
        mem_bk.as_ref(),
        tiled_prior.as_ref(),
        cfg,
        emit_future,
        want_rd,
        true,
    )?;

    let (mean_frame, flow_dispersion) = ensemble_mean_and_dispersion_4d(&sampled.frame, b, num_samples)?;

    let (mean_future_pyramid, future_feat_dispersion) = match sampled.future_pyramid.as_ref() {
        Some(fp) => {
            let (mf3, d3) = ensemble_mean_and_dispersion_4d(&fp.f3, b, num_samples)?;
            let (mf4, d4) = ensemble_mean_and_dispersion_4d(&fp.f4, b, num_samples)?;
            let (mf5, d5) = ensemble_mean_and_dispersion_4d(&fp.f5, b, num_samples)?;
            (Some(FuturePyramid { f3: mf3, f4: mf4, f5: mf5 }), Some((d3 + d4 + d5) / 3.0))
        }
        None => (None, None),
    };

    let memory_out = match sampled.memory {
        Some(m) => Some(ensemble_mean_only_4d(&m, b, num_samples)?),
        None => None,
    };

    let (reward_mean, reward_std) = match sampled.reward.as_ref() {
        Some(rt) => {
            let vals = rt.to_dtype(DType::F32)?.to_device(Device::Cpu)?.to_vec::<f32>()?;
            ensure_omni!(
                vals.len() == bk,
                "sample_next_frame_omni_ensemble: reward expected {bk} elements, got {}",
                vals.len()
            );
            let mut mean_acc = 0.0f64;
            let mut std_acc = 0.0f64;
            for bi in 0..b {
                let row = &vals[bi * num_samples..(bi + 1) * num_samples];
                let decoded: Vec<f64> = row.iter().map(|&r| f64::from(symexp_f32(r))).collect();
                let m = decoded.iter().sum::<f64>() / num_samples as f64;
                let v = if num_samples <= 1 {
                    0.0
                } else {
                    decoded.iter().map(|&x| (x - m) * (x - m)).sum::<f64>() / num_samples as f64
                };
                mean_acc += m;
                std_acc += v.max(0.0).sqrt();
            }
            (Some((mean_acc / b as f64) as f32), Some((std_acc / b as f64) as f32))
        }
        None => (None, None),
    };

    let (done_prob_mean, done_entropy, done_bald_mi) = match sampled.done_logits.as_ref() {
        Some(dt) => {
            let vals = dt.to_dtype(DType::F32)?.to_device(Device::Cpu)?.to_vec::<f32>()?;
            ensure_omni!(
                vals.len() == bk * 2,
                "sample_next_frame_omni_ensemble: done_logits expected {} elements, got {}",
                bk * 2,
                vals.len()
            );
            let mut p_acc = 0.0f64;
            let mut h_acc = 0.0f64;
            let mut mi_acc = 0.0f64;
            let mut probs = Vec::with_capacity(num_samples);
            for bi in 0..b {
                probs.clear();
                for ki in 0..num_samples {
                    let base = (bi * num_samples + ki) * 2;
                    probs.push(done_prob_from_logits(vals[base], vals[base + 1])?);
                }
                let (pm, hp, mi) = binary_entropy_and_bald_mi(&probs)?;
                p_acc += f64::from(pm);
                h_acc += f64::from(hp);
                mi_acc += f64::from(mi);
            }
            let inv_b = 1.0 / b as f64;
            (Some((p_acc * inv_b) as f32), Some((h_acc * inv_b) as f32), Some((mi_acc * inv_b) as f32))
        }
        None => (None, None, None),
    };

    Ok(OmniEnsembleOutput {
        frames: sampled.frame,
        mean_frame,
        future_pyramids: sampled.future_pyramid,
        mean_future_pyramid,
        memory: memory_out,
        num_samples,
        flow_dispersion,
        future_feat_dispersion,
        reward_mean,
        reward_std,
        done_prob_mean,
        done_entropy,
        done_bald_mi,
    })
}

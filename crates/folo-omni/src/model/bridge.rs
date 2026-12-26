//! Bidirectional Vision ↔ World bridges:
//! - [`OmniPerceptionContext`]: once-per-step perception summary extracted outside the ODE substep loop.
//! - [`ObjectPriorInjector`]: zero-initialised Vision → World bottleneck + conditioning injector.
//! - [`FuturePyramid`] & [`FuturePyramidAdapter`]: World → Vision future multi-scale feature pyramid.

use folo_core::rng::Rng;
use folo_core::{DType, NormAct, Tensor, with_autocast};
use folo_nn::{Conv2d, Conv2dConfig, FiLM, Forward, GroupNorm, Linear, Module};
use folo_vision::model::v2::HeadOutputV2;

use super::dynamics::{DynamicsInput, EncoderMidOutput, TrunkPath};
use super::fused_gpu::group_norm_film_act_infer;
use super::neck::OmniNeckFeatures;
use super::ops::{ConvGnSilu, match_dtype, safe_groups, spatial_max_safe};
use crate::config::{MAX_BRIDGE_LOOPS, OmniModelConfig};
use crate::error::{OmniError, Result, ensure_omni};

/// Perception summary extracted ONCE per environment step outside the ODE substep loop.
///
/// Consumed by [`ObjectPriorInjector`] (Vision → World conditioning) and [`super::dynamics::OmniRewardDoneHead`]
/// (object-grounded reward/done estimation).
#[derive(Debug, Clone)]
pub struct OmniPerceptionContext {
    /// Latest frame P3 neck features `[B, neck_c3, H/8, W/8]`.
    pub n3: Tensor,
    /// Latest frame P4 neck features `[B, neck_c4, H/16, W/16]`.
    pub n4: Tensor,
    /// Latest frame P5 neck features `[B, neck_c5, H/32, W/32]`.
    pub n5: Tensor,
    /// Latest frame P3 class saliency map `sigmoid(cls_logits_3)` `[B, num_classes, H/8, W/8]`.
    pub s3: Tensor,
    /// Latest frame P4 class saliency map `sigmoid(cls_logits_4)` `[B, num_classes, H/16, W/16]`.
    pub s4: Tensor,
    /// Latest frame P5 class saliency map `sigmoid(cls_logits_5)` `[B, num_classes, H/32, W/32]`.
    pub s5: Tensor,
    /// Temporal P3 feature motion `n3_last - n3_prev` (or zeros when `context_len == 1`) `[B, neck_c3, H/8, W/8]`.
    pub delta_n3: Tensor,
    /// Global P5 scene descriptor `cat[GAP(p5), GMP(p5)]` `[B, 2 * enc_c5]`.
    pub scene_vec: Tensor,
}

impl OmniPerceptionContext {
    pub(crate) fn try_map(&self, mut f: impl FnMut(&Tensor) -> Result<Tensor>) -> Result<Self> {
        Ok(Self {
            n3: f(&self.n3)?,
            n4: f(&self.n4)?,
            n5: f(&self.n5)?,
            s3: f(&self.s3)?,
            s4: f(&self.s4)?,
            s5: f(&self.s5)?,
            delta_n3: f(&self.delta_n3)?,
            scene_vec: f(&self.scene_vec)?,
        })
    }

    pub(crate) fn try_zip_map(
        &self,
        other: &Self,
        mut f: impl FnMut(&Tensor, &Tensor) -> Result<Tensor>,
    ) -> Result<Self> {
        Ok(Self {
            n3: f(&self.n3, &other.n3)?,
            n4: f(&self.n4, &other.n4)?,
            n5: f(&self.n5, &other.n5)?,
            s3: f(&self.s3, &other.s3)?,
            s4: f(&self.s4, &other.s4)?,
            s5: f(&self.s5, &other.s5)?,
            delta_n3: f(&self.delta_n3, &other.delta_n3)?,
            scene_vec: f(&self.scene_vec, &other.scene_vec)?,
        })
    }
}

/// Precomputed Vision → World conditioning tensors extracted ONCE per environment step outside
/// the multi-step ODE loop (and optionally cached across consecutive `TemporalDetectEngine` frames).
#[derive(Debug, Clone)]
pub(crate) struct PreparedObjectPrior {
    /// Bottleneck spatial residual `[B, c_mid, H/8, W/8]`.
    pub spatial: Tensor,
    /// AdaGN conditioning vector residual `[B, cond_dim]`.
    pub cond: Tensor,
    /// Optional pre-pooled object grounding `[B, 2 * nc + neck_c3]` =
    /// `cat[GAP(s3), GMP(s3), GAP(|delta_n3|)]` for [`super::dynamics::OmniRewardDoneHead`].
    pub grounding: Option<Tensor>,
}

/// Pre-pool object-grounding descriptor `cat[GAP(s3), GMP(s3), GAP(|delta_n3|)]` once per step.
pub(crate) fn pool_object_grounding(s3: &Tensor, delta_n3: &Tensor) -> Result<Tensor> {
    let s3_mean = s3.mean([2, 3], false)?;
    let dt = s3_mean.dtype();
    let s3_max = spatial_max_safe(s3, dt)?;
    let dn3_abs_mean = match_dtype(&delta_n3.abs()?.mean([2, 3], false)?, dt)?;
    Ok(Tensor::cat(&[s3_mean, s3_max, dn3_abs_mean], 1)?)
}

/// Parameter-free RMS normalization along the last dimension of a 2-D `[B, D]` vector:
/// `x / sqrt(mean(x^2, dim=-1) + 1e-6)`, computed in `F32` with autocast disabled so `F16` AMP
/// neither overflows `x^2` nor underflows `1e-6`, then cast to `target_dt`.
fn rms_normalize_2d(x: &Tensor, target_dt: DType) -> Result<Tensor> {
    const RMS_EPS: f32 = 1e-6;
    let normed = with_autocast(false, || -> Result<Tensor> {
        let xf = match_dtype(x, DType::F32)?;
        let rms = xf.square()?.mean([1], true)?.add_scalar(RMS_EPS)?.sqrt()?;
        Ok(xf.div(&rms)?)
    })?;
    match_dtype(&normed, target_dt)
}

/// Vision → World bridge injecting spatial object/motion priors into `OmniDynamicsCore`'s `H/8`
/// bottleneck and global scene/saliency modulation into the AdaGN conditioning vector `cond`.
///
/// Both output projections (`spatial_proj` and `cond_fc2`) are **zero-initialised** so at init
/// both residuals are identically `0.0`, preserving `x1_hat == (1 - tau) * c_last` exact.
pub struct ObjectPriorInjector {
    /// Spatial pre-norm over `cat[n3, s3, delta_n3]` (`2 * neck_c3 + num_classes`).
    pub spatial_norm: GroupNorm,
    /// Optional 4× strided spatial downsampler (`H/8 -> H/16 -> H/32`) when `pixel_perception == true`.
    pub spatial_down: Option<(ConvGnSilu, ConvGnSilu)>,
    /// Zero-initialised `Conv1x1` residual into bottleneck (`H/8` or `H/32` when `pixel_perception`).
    pub spatial_proj: Conv2d,
    /// Global scene/saliency MLP hidden layer (`neck_c4 + nc + neck_c5 + nc + 2 * enc_c5 -> cond_dim`).
    pub cond_fc1: Linear,
    /// Zero-initialised global conditioning modulation (`cond_dim -> cond_dim`).
    pub cond_fc2: Linear,
    neck_c3: usize,
    neck_c4: usize,
    neck_c5: usize,
    num_classes: usize,
    scene_dim: usize,
    normalize_scene_prior: bool,
}

impl ObjectPriorInjector {
    /// Construct a zero-initialised [`ObjectPriorInjector`] matching `config`.
    pub fn new(config: &OmniModelConfig, rng: &mut Rng) -> Result<Self> {
        let spec = config.scale.spec();
        let [neck_c3, neck_c4, neck_c5] = spec.neck;
        let enc_c5 = spec.encoder[5];
        let c_mid = spec.dynamics[3];
        let nc = config.num_classes;
        let scene_dim = 2 * enc_c5;

        let spatial_in_ch = 2 * neck_c3 + nc;
        let spatial_norm = GroupNorm::new(safe_groups(spec.groups, spatial_in_ch), spatial_in_ch)?;
        let (spatial_down, proj_in_ch) = if config.pixel_perception {
            let d1 = ConvGnSilu::new(spatial_in_ch, c_mid, 3, 2, 1, spec.groups, rng)?;
            let d2 = ConvGnSilu::new(c_mid, c_mid, 3, 2, 1, spec.groups, rng)?;
            (Some((d1, d2)), c_mid)
        } else {
            (None, spatial_in_ch)
        };
        let spatial_proj = Conv2d::from_tensors(
            Conv2dConfig::new(proj_in_ch, c_mid, 1).padding(0),
            Tensor::zeros([c_mid, proj_in_ch, 1, 1]).requires_grad_(),
            Some(Tensor::zeros([c_mid]).requires_grad_()),
        )?;

        let global_in_dim = neck_c4 + nc + neck_c5 + nc + scene_dim;
        let cond_fc1 = Linear::new(global_in_dim, spec.cond_dim, true, rng);
        let cond_fc2 = Linear::from_tensors(
            Tensor::zeros([spec.cond_dim, spec.cond_dim]).requires_grad_(),
            Some(Tensor::zeros([spec.cond_dim]).requires_grad_()),
        )?;

        Ok(Self {
            spatial_norm,
            spatial_down,
            spatial_proj,
            cond_fc1,
            cond_fc2,
            neck_c3,
            neck_c4,
            neck_c5,
            num_classes: nc,
            scene_dim,
            normalize_scene_prior: config.normalize_scene_prior,
        })
    }

    /// Whether global `GAP(n4)`, `GAP(n5)`, and `scene_vec` inputs are RMS-normalized before `cond_fc1`.
    pub const fn normalize_scene_prior(&self) -> bool {
        self.normalize_scene_prior
    }

    /// Compute `(spatial_delta [B, c_mid, H/8, W/8], cond_delta [B, cond_dim])` from `ctx`.
    pub fn forward(&self, ctx: &OmniPerceptionContext) -> Result<(Tensor, Tensor)> {
        let (b, cn3, h3, w3) = ctx.n3.dims4()?;
        let (bs3, cs3, hs3, ws3) = ctx.s3.dims4()?;
        let (bd3, cd3, hd3, wd3) = ctx.delta_n3.dims4()?;
        ensure_omni!(
            cn3 == self.neck_c3
                && cs3 == self.num_classes
                && cd3 == self.neck_c3
                && (bs3, hs3, ws3) == (b, h3, w3)
                && (bd3, hd3, wd3) == (b, h3, w3),
            "ObjectPriorInjector: spatial context mismatch (n3={:?}, s3={:?}, delta_n3={:?}; expected nc={}, neck_c3={})",
            ctx.n3.dims(),
            ctx.s3.dims(),
            ctx.delta_n3.dims(),
            self.num_classes,
            self.neck_c3
        );
        let (_, cn4, _, _) = ctx.n4.dims4()?;
        let (_, cs4, _, _) = ctx.s4.dims4()?;
        let (_, cn5, _, _) = ctx.n5.dims4()?;
        let (_, cs5, _, _) = ctx.s5.dims4()?;
        let (bsv, dsv) = ctx.scene_vec.dims2()?;
        ensure_omni!(
            cn4 == self.neck_c4
                && cs4 == self.num_classes
                && cn5 == self.neck_c5
                && cs5 == self.num_classes
                && bsv == b
                && dsv == self.scene_dim,
            "ObjectPriorInjector: global context mismatch (n4={:?}, s4={:?}, n5={:?}, s5={:?}, scene_vec={:?})",
            ctx.n4.dims(),
            ctx.s4.dims(),
            ctx.n5.dims(),
            ctx.s5.dims(),
            ctx.scene_vec.dims()
        );

        // Align inputs to the active compute dtype: stay in `F16` under AMP autocast or `F16`
        // inference so `spatial_norm`, `spatial_proj`, `cond_fc1`, and `cond_fc2` avoid mid-graph
        // `F16 -> F32 -> F16` cast ping-pong while still matching weight dtype outside autocast.
        let amp_f16 = folo_core::autocast_dtype() == Some(DType::F16)
            && folo_core::backend::computes_f16(ctx.n3.device());
        let sp_w_dt = self.spatial_proj.weight.dtype();
        let sp_dt = if sp_w_dt == DType::F16 || amp_f16 { DType::F16 } else { sp_w_dt };
        let sp_cat = Tensor::cat(
            &[match_dtype(&ctx.n3, sp_dt)?, match_dtype(&ctx.s3, sp_dt)?, match_dtype(&ctx.delta_n3, sp_dt)?],
            1,
        )?;
        let sp_act = group_norm_film_act_infer(&self.spatial_norm, &sp_cat, None, None, NormAct::Silu)?;
        let sp_feat = match &self.spatial_down {
            Some((d1, d2)) => d2.forward(&d1.forward(&sp_act)?)?,
            None => sp_act,
        };
        let spatial_delta = self.spatial_proj.forward(&sp_feat)?;

        let fc_w_dt = self.cond_fc1.weight.dtype();
        let fc_dt = if fc_w_dt == DType::F16 || amp_f16 { DType::F16 } else { fc_w_dt };
        let gap_n4_raw = ctx.n4.mean([2, 3], false)?;
        let gap_n5_raw = ctx.n5.mean([2, 3], false)?;
        let (gap_n4, gap_n5, sv) = if self.normalize_scene_prior {
            (
                rms_normalize_2d(&gap_n4_raw, fc_dt)?,
                rms_normalize_2d(&gap_n5_raw, fc_dt)?,
                rms_normalize_2d(&ctx.scene_vec, fc_dt)?,
            )
        } else {
            (
                match_dtype(&gap_n4_raw, fc_dt)?,
                match_dtype(&gap_n5_raw, fc_dt)?,
                match_dtype(&ctx.scene_vec, fc_dt)?,
            )
        };
        let gap_s4 = match_dtype(&ctx.s4.mean([2, 3], false)?, fc_dt)?;
        let gap_s5 = match_dtype(&ctx.s5.mean([2, 3], false)?, fc_dt)?;
        let g_cat = Tensor::cat(&[gap_n4, gap_s4, gap_n5, gap_s5, sv], 1)?;
        let g_hid = self.cond_fc1.forward(&g_cat)?.silu()?;
        let cond_delta = self.cond_fc2.forward(&g_hid)?;

        Ok((spatial_delta, cond_delta))
    }

    /// Precompute `(spatial_delta, cond_delta)` and optional pooled object grounding ONCE per
    /// environment step outside multi-step ODE / CFG loops so [`OmniPerceptionContext`] can be
    /// dropped before `OmniDynamicsCore` allocates its UNet buffers.
    pub(crate) fn prepare(
        &self,
        ctx: &OmniPerceptionContext,
        include_grounding: bool,
    ) -> Result<PreparedObjectPrior> {
        let (spatial, cond) = self.forward(ctx)?;
        let grounding =
            if include_grounding { Some(pool_object_grounding(&ctx.s3, &ctx.delta_n3)?) } else { None };
        Ok(PreparedObjectPrior { spatial, cond, grounding })
    }
}

impl Module for ObjectPriorInjector {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("spatial_norm", &self.spatial_norm);
        if let Some((d1, d2)) = &self.spatial_down {
            f("spatial_down1", d1);
            f("spatial_down2", d2);
        }
        f("spatial_proj", &self.spatial_proj);
        f("cond_fc1", &self.cond_fc1);
        f("cond_fc2", &self.cond_fc2);
    }
}

/// World → Vision future feature pyramid emitted by [`FuturePyramidAdapter`].
///
/// Matches the exact shapes of [`OmniNeckFeatures`] `{ n3, n4, n5 }`, plugging straight into both
/// [`super::detect_head::OmniDetectHead`] (anticipatory future detection) and
/// [`super::neck::PredictiveFusionGate`] (temporal occlusion/stress recovery).
#[derive(Debug, Clone)]
pub struct FuturePyramid {
    /// Stride-8 future features `[B, neck_c3, H/8, W/8]`.
    pub f3: Tensor,
    /// Stride-16 future features `[B, neck_c4, H/16, W/16]`.
    pub f4: Tensor,
    /// Stride-32 future features `[B, neck_c5, H/32, W/32]`.
    pub f5: Tensor,
}

impl FuturePyramid {
    /// View this [`FuturePyramid`] as [`OmniNeckFeatures`] for direct decoding via [`super::detect_head::OmniDetectHead`].
    pub fn as_neck_features(&self) -> OmniNeckFeatures {
        OmniNeckFeatures { n2: None, n3: self.f3.clone(), n4: self.f4.clone(), n5: self.f5.clone() }
    }
}

/// World → Vision adapter projecting `OmniDynamicsCore`'s post-`mid_res2` feature `d3`
/// modulated by `cond` into a 3-scale [`FuturePyramid`] `{ f3, f4, f5 }`:
/// - Standard mode (`pixel_perception == false`): `d3 (H_op/8) -> proj3 (f3) -> down4 (f4) -> down5 (f5)`.
/// - Decoupled pixel-perception mode (`pixel_perception == true`, `d4` latents):
///   `d3 (H/32) -> proj5 (f5) -> up2x + up4 (f4, H/16) -> up2x + up3 (f3, H/8)`.
pub struct FuturePyramidAdapter {
    /// Pre-FiLM GroupNorm on `d3` (`c_mid`).
    pub norm: GroupNorm,
    /// Action/time conditioning FiLM modulation on `d3`.
    pub film: FiLM,
    /// 1×1 projection `c_mid -> neck_c3` at `H_op/8` (`pixel_perception == false`).
    pub proj3: Option<ConvGnSilu>,
    /// Stride-2 `Conv3x3 + GroupNorm + SiLU` (`neck_c3 -> neck_c4`) producing `f4` (`pixel_perception == false`).
    pub down4: Option<ConvGnSilu>,
    /// Stride-2 `Conv3x3 + GroupNorm + SiLU` (`neck_c4 -> neck_c5`) producing `f5` (`pixel_perception == false`).
    pub down5: Option<ConvGnSilu>,
    /// 1×1 projection `c_mid -> neck_c5` at `H/32` (`pixel_perception == true`).
    pub proj5: Option<ConvGnSilu>,
    /// 2× upsample refinement `Conv3x3 + GroupNorm + SiLU` (`neck_c5 -> neck_c4`) producing `f4` (`pixel_perception == true`).
    pub up4: Option<ConvGnSilu>,
    /// 2× upsample refinement `Conv3x3 + GroupNorm + SiLU` (`neck_c4 -> neck_c3`) producing `f3` (`pixel_perception == true`).
    pub up3: Option<ConvGnSilu>,
    c_mid: usize,
}

impl FuturePyramidAdapter {
    /// Construct a [`FuturePyramidAdapter`] matching `config`.
    pub fn new(config: &OmniModelConfig, rng: &mut Rng) -> Result<Self> {
        let spec = config.scale.spec();
        let c_mid = spec.dynamics[3];
        let [nc3, nc4, nc5] = spec.neck;
        let groups = spec.groups;

        let norm = GroupNorm::new(safe_groups(groups, c_mid), c_mid)?;
        let film = FiLM::new(spec.cond_dim, c_mid)?;
        if config.pixel_perception {
            let proj5 = ConvGnSilu::new(c_mid, nc5, 1, 1, 0, groups, rng)?;
            let up4 = ConvGnSilu::new(nc5, nc4, 3, 1, 1, groups, rng)?;
            let up3 = ConvGnSilu::new(nc4, nc3, 3, 1, 1, groups, rng)?;
            Ok(Self {
                norm,
                film,
                proj3: None,
                down4: None,
                down5: None,
                proj5: Some(proj5),
                up4: Some(up4),
                up3: Some(up3),
                c_mid,
            })
        } else {
            let proj3 = ConvGnSilu::new(c_mid, nc3, 1, 1, 0, groups, rng)?;
            let down4 = ConvGnSilu::new(nc3, nc4, 3, 2, 1, groups, rng)?;
            let down5 = ConvGnSilu::new(nc4, nc5, 3, 2, 1, groups, rng)?;
            Ok(Self {
                norm,
                film,
                proj3: Some(proj3),
                down4: Some(down4),
                down5: Some(down5),
                proj5: None,
                up4: None,
                up3: None,
                c_mid,
            })
        }
    }

    /// Project dynamics bottleneck `d3 [B, c_mid, H_mid, W_mid]` and `cond [B, cond_dim]` into [`FuturePyramid`].
    pub fn forward(&self, d3: &Tensor, cond: &Tensor) -> Result<FuturePyramid> {
        let (_, c, _, _) = d3.dims4().map_err(|_| {
            OmniError::Invalid(format!(
                "FuturePyramidAdapter: expected [B, {}, H_mid, W_mid], got {:?}",
                self.c_mid,
                d3.dims()
            ))
        })?;
        ensure_omni!(c == self.c_mid, "FuturePyramidAdapter: d3 channels {c} != expected {}", self.c_mid);
        let (scale, shift) = self.film.project(cond)?;
        let h = group_norm_film_act_infer(&self.norm, d3, Some(&scale), Some(&shift), NormAct::Silu)?;
        if let Some(ref proj5) = self.proj5 {
            let f5 = proj5.forward(&h)?;
            let f4 = refine_up(self.up4.as_ref().expect("up4"), &f5)?;
            let f3 = refine_up(self.up3.as_ref().expect("up3"), &f4)?;
            Ok(FuturePyramid { f3, f4, f5 })
        } else {
            let f3 = self.proj3.as_ref().expect("proj3").forward(&h)?;
            let f4 = self.down4.as_ref().expect("down4").forward(&f3)?;
            let f5 = self.down5.as_ref().expect("down5").forward(&f4)?;
            Ok(FuturePyramid { f3, f4, f5 })
        }
    }
}

fn refine_up(layer: &ConvGnSilu, x: &Tensor) -> Result<Tensor> {
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(y) = super::upsample::coarse_projection(x, &layer.conv)? {
        return group_norm_film_act_infer(&layer.norm, &y, None, None, NormAct::Silu);
    }
    layer.forward(&x.upsample_nearest2d(2)?)
}

impl Module for FuturePyramidAdapter {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("norm", &self.norm);
        f("film", &self.film);
        if let Some(ref p3) = self.proj3 {
            f("proj3", p3);
        }
        if let Some(ref d4) = self.down4 {
            f("down4", d4);
        }
        if let Some(ref d5) = self.down5 {
            f("down5", d5);
        }
        if let Some(ref p5) = self.proj5 {
            f("proj5", p5);
        }
        if let Some(ref u4) = self.up4 {
            f("up4", u4);
        }
        if let Some(ref u3) = self.up3 {
            f("up3", u3);
        }
    }
}

/// Device-resident output of one looped bidirectional Perception ↔ Dynamics equilibrium pass
/// ([`super::FoloOmniModel::refine_bridge_equilibrium`]).
#[derive(Debug, Clone)]
pub struct EquilibriumBridgeOutput {
    /// Equilibrium-refined multi-scale neck features `{ n3, n4, n5 }`.
    pub neck: OmniNeckFeatures,
    /// Perception context updated with the final refined `{ n3, n4, n5 }`, refreshed class
    /// saliency `{ s3, s4, s5 }`, and consistent temporal `delta_n3`.
    pub ctx: OmniPerceptionContext,
    /// Final World → Vision [`FuturePyramid`] emitted on the last equilibrium iteration.
    pub future_pyramid: FuturePyramid,
    /// Final causal dynamics bottleneck tensor `d3`.
    pub d3: Tensor,
    /// Final effective AdaGN conditioning vector `cond_eff`.
    pub cond_eff: Tensor,
    /// Optional updated recurrent spatial memory from the final causal bottleneck pass.
    pub memory_out: Option<Tensor>,
    /// Number of equilibrium loop iterations executed (`>= 1`).
    pub loops_executed: usize,
}

/// Krasnoselskii-Mann harmonic damping step `omega_k = 1 / (k + 1)` for 0-based loop index `k`.
///
/// Satisfies `omega_0 = 1.0` (so a single iteration equals standard [`super::PredictiveFusionGate`]),
/// `sum_k omega_k = inf`, and `sum_k omega_k^2 < inf` for damped fixed-point convergence with zero
/// extra parameters.
#[inline]
pub fn bridge_damping_omega(step_idx: usize) -> f32 {
    1.0 / ((step_idx.saturating_add(1)) as f32)
}

/// Apply damped fixed-point relaxation between previous neck features `n^{(k)}` and gate-fused
/// features `g^{(k)} = PredictiveFusionGate(n^{(k)}, f^{(k)})`:
///
/// ```text
/// n^{(k+1)} = n^{(k)} + omega * (g^{(k)} - n^{(k)})  ==  (1 - omega) * n^{(k)} + omega * g^{(k)}
/// ```
///
/// Written in residual form so when `g^{(k)} == n^{(k)}` (exact step-0 `gamma == 0` init),
/// `n^{(k+1)} == n^{(k)}` **bit-identically** for every `omega in [0, 1]`.
pub fn damped_relax_neck(
    prev: &OmniNeckFeatures,
    fused: &OmniNeckFeatures,
    omega: f32,
) -> Result<OmniNeckFeatures> {
    ensure_omni!(
        omega.is_finite() && (0.0..=1.0).contains(&omega),
        "damped_relax_neck: omega must be finite in [0.0, 1.0], got {omega}"
    );
    if omega == 1.0 {
        let mut out = fused.clone();
        if out.n2.is_none() {
            out.n2 = prev.n2.clone();
        }
        return Ok(out);
    }
    if omega == 0.0 {
        let mut out = prev.clone();
        if out.n2.is_none() {
            out.n2 = fused.n2.clone();
        }
        return Ok(out);
    }
    let relax = |a: &Tensor, b: &Tensor| -> Result<Tensor> {
        let b_c = match_dtype(b, a.dtype())?;
        Ok(a.add(&b_c.sub(a)?.mul_scalar(omega)?)?)
    };
    Ok(OmniNeckFeatures {
        n2: fused.n2.clone().or_else(|| prev.n2.clone()),
        n3: relax(&prev.n3, &fused.n3)?,
        n4: relax(&prev.n4, &fused.n4)?,
        n5: relax(&prev.n5, &fused.n5)?,
    })
}

impl super::FoloOmniModel {
    /// Run `self.config().bridge_loops` iterations of the damped bidirectional Perception ↔
    /// Dynamics equilibrium bridge (`ObjectPriorInjector -> causal dynamics bottleneck ->
    /// FuturePyramidAdapter -> PredictiveFusionGate`) with zero extra parameters.
    #[allow(clippy::too_many_arguments)]
    pub fn refine_bridge_equilibrium(
        &self,
        ctx: &OmniPerceptionContext,
        x_t: &Tensor,
        context: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        action: &Tensor,
        memory: Option<&Tensor>,
    ) -> Result<EquilibriumBridgeOutput> {
        self.refine_bridge_equilibrium_with_n2(ctx, None, x_t, context, t, tau, action, memory, None)
    }

    /// Run an explicit number of bidirectional Perception ↔ Dynamics equilibrium loop iterations
    /// (`loops in 1..=MAX_BRIDGE_LOOPS`).
    #[allow(clippy::too_many_arguments)]
    pub fn refine_bridge_equilibrium_with_loops(
        &self,
        initial_ctx: &OmniPerceptionContext,
        x_t: &Tensor,
        context: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        action: &Tensor,
        memory: Option<&Tensor>,
        loops: usize,
    ) -> Result<EquilibriumBridgeOutput> {
        self.refine_bridge_equilibrium_with_n2(
            initial_ctx,
            None,
            x_t,
            context,
            t,
            tau,
            action,
            memory,
            Some(loops),
        )
    }

    /// Run bidirectional Perception ↔ Dynamics equilibrium refinement while carrying an optional
    /// stride-4 `n2` feature map (e.g. from [`FoloOmniModel::extract_perception_context_with_n2`]
    /// on `pixel_perception = true` models) into [`EquilibriumBridgeOutput::neck`]. Uses
    /// `self.config().bridge_loops` when `loops` is `None`.
    #[allow(clippy::too_many_arguments)]
    pub fn refine_bridge_equilibrium_with_n2(
        &self,
        initial_ctx: &OmniPerceptionContext,
        initial_n2: Option<&Tensor>,
        x_t: &Tensor,
        context: &Tensor,
        t: &Tensor,
        tau: &Tensor,
        action: &Tensor,
        memory: Option<&Tensor>,
        loops: Option<usize>,
    ) -> Result<EquilibriumBridgeOutput> {
        let loops = loops.unwrap_or(self.config().bridge_loops);
        ensure_omni!(
            (1..=MAX_BRIDGE_LOOPS).contains(&loops),
            "FoloOmniModel::refine_bridge_equilibrium: loops must be in 1..={MAX_BRIDGE_LOOPS}, got {loops}"
        );
        if loops > 1 {
            ensure_omni!(
                self.object_prior.is_some() && self.predictive_gate.is_some(),
                "FoloOmniModel::refine_bridge_equilibrium: loops ({loops}) > 1 requires both object_prior and predictive_gate"
            );
        }
        let mut cur_ctx = initial_ctx.clone();
        let mut cur_neck = OmniNeckFeatures {
            n2: initial_n2.cloned(),
            n3: initial_ctx.n3.clone(),
            n4: initial_ctx.n4.clone(),
            n5: initial_ctx.n5.clone(),
        };
        let has_temporal_delta = self.config().context_len >= 2;
        let mut last_out: Option<(FuturePyramid, Tensor, Tensor, Option<Tensor>)> = None;

        for k in 0..loops {
            let (prior_spatial, prior_cond) = match &self.object_prior {
                Some(inj) => {
                    let (sp, cd) = inj.forward(&cur_ctx)?;
                    (Some(sp), Some(cd))
                }
                None => (None, None),
            };
            let input = DynamicsInput { x_t, context, t, tau, action, memory };
            let EncoderMidOutput { d3, cond_eff, memory_out, .. } = self.dynamics.forward_encoder_mid(
                input,
                prior_spatial.as_ref(),
                prior_cond.as_ref(),
                TrunkPath::Bottleneck,
            )?;
            let fp = self.future_adapter.forward(&d3, &cond_eff)?;
            let fused = match &self.predictive_gate {
                Some(gate) => gate.forward(&cur_neck, &fp)?,
                None => cur_neck.clone(),
            };
            let mut next_neck = damped_relax_neck(&cur_neck, &fused, bridge_damping_omega(k))?;
            if let Some(ref sm) = self.bridge_step_mod {
                next_neck = sm.modulate_neck(&next_neck, k)?;
            }
            let [cls3, cls4, cls5] = self.detect_head.forward_cls_maps_only(&next_neck)?;
            let delta_n3 = if has_temporal_delta {
                let diff = next_neck.n3.sub(&match_dtype(&initial_ctx.n3, next_neck.n3.dtype())?)?;
                match_dtype(&initial_ctx.delta_n3, diff.dtype())?.add(&diff)?
            } else {
                initial_ctx.delta_n3.clone()
            };
            cur_ctx = OmniPerceptionContext {
                n3: next_neck.n3.clone(),
                n4: next_neck.n4.clone(),
                n5: next_neck.n5.clone(),
                s3: cls3.sigmoid()?,
                s4: cls4.sigmoid()?,
                s5: cls5.sigmoid()?,
                delta_n3,
                scene_vec: initial_ctx.scene_vec.clone(),
            };
            cur_neck = next_neck;
            last_out = Some((fp, d3, cond_eff, memory_out));
        }
        let (future_pyramid, d3, cond_eff, memory_out) = last_out.expect("loops >= 1");
        Ok(EquilibriumBridgeOutput {
            neck: cur_neck,
            ctx: cur_ctx,
            future_pyramid,
            d3,
            cond_eff,
            memory_out,
            loops_executed: loops,
        })
    }

    /// Extract perception from `context`, refine `{ n3, n4, n5 }` via `self.config().bridge_loops`
    /// causal (`z0 = 0, t = 0`) equilibrium bridge iterations, and decode detections from the
    /// equilibrium-refined neck.
    pub fn forward_vision_equilibrium(
        &self,
        context: &Tensor,
        action: &Tensor,
        tau: &Tensor,
        memory: Option<&Tensor>,
        eval_mode: bool,
    ) -> Result<(HeadOutputV2, EquilibriumBridgeOutput)> {
        ensure_omni!(
            !self.config().pixel_perception,
            "FoloOmniModel::forward_vision_equilibrium: pixel_perception=true requires full-res RGB perception; call extract_perception_context_with_n2 and refine_bridge_equilibrium_with_n2 directly"
        );
        let (initial_ctx, initial_n2) = self.extract_perception_context_with_n2(context)?;
        let (b, _, h, w) = context.dims4()?;
        let c_z = self.config().latent_channels;
        let dev = context.device();
        let dt = context.dtype();
        let z0 = Tensor::zeros_with([b, c_z, h, w], dt, dev)?;
        let t0 = Tensor::zeros_with([b], dt, dev)?;
        let eq = self.refine_bridge_equilibrium_with_n2(
            &initial_ctx,
            initial_n2.as_ref(),
            &z0,
            context,
            &t0,
            tau,
            action,
            memory,
            None,
        )?;
        let ds = self.config().perception_downsample();
        let (head, _) = self.detect_head.forward_with_cls_maps_mode(&eq.neck, [h * ds, w * ds], eval_mode)?;
        Ok((head, eq))
    }
}

/// Refine `initial_ctx` through `model.config().bridge_loops - 1` strictly causal (`z0 = 0, t = 0`)
/// equilibrium iterations when `bridge_loops > 1`, returning `Ok(None)` with zero extra ops when
/// `bridge_loops <= 1`.
pub(crate) fn refine_ctx_for_dynamics(
    model: &super::FoloOmniModel,
    initial_ctx: &OmniPerceptionContext,
    context: &Tensor,
    tau: &Tensor,
    action: &Tensor,
    memory: Option<&Tensor>,
) -> Result<Option<OmniPerceptionContext>> {
    let extra_loops = model.config().bridge_loops.saturating_sub(1);
    if extra_loops == 0 {
        return Ok(None);
    }
    let (b, _, h, w) = context.dims4()?;
    let c_z = model.config().latent_channels;
    let dev = context.device();
    let dt = context.dtype();
    let z0 = Tensor::zeros_with([b, c_z, h, w], dt, dev)?;
    let t0 = Tensor::zeros_with([b], dt, dev)?;
    let out = model.refine_bridge_equilibrium_with_loops(
        initial_ctx,
        &z0,
        context,
        &t0,
        tau,
        action,
        memory,
        extra_loops,
    )?;
    Ok(Some(out.ctx))
}

#[cfg(test)]
mod tests {
    use folo_core::rng::Rng;
    use folo_core::{DType, Tensor, no_grad, with_autocast};
    use folo_nn::Module;

    use super::{ObjectPriorInjector, OmniPerceptionContext};
    use crate::test_util::{gpu, tiny_disc_cfg, to_cpu_f32};

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn both_coarse_refinements_match_explicit_resize_normalization_and_silu() -> super::Result<()> {
        use crate::test_util::assert_close;
        use folo_core::NormAct;

        let mut rng = Rng::seed(2316);
        let mut cfg = tiny_disc_cfg(3).with_latent(4, 4).with_pixel_perception(true);
        cfg.image_size = [256, 256];
        let spec = cfg.scale.spec();
        let adapter = super::FuturePyramidAdapter::new(&cfg, &mut rng)?;
        let d3 = Tensor::randn([1, spec.dynamics[3], 8, 8], 0., 0.5, &mut rng);
        let cond = Tensor::randn([1, spec.cond_dim], 0., 0.5, &mut rng);
        let _guard = no_grad();
        let got = adapter.forward(&d3, &cond)?;
        let (scale, shift) = adapter.film.project(&cond)?;
        let h = adapter.norm.forward_film_act(&d3, Some(&scale), Some(&shift), NormAct::Silu)?;
        let f5 = adapter.proj5.as_ref().unwrap().forward(&h)?;
        let f4 = adapter.up4.as_ref().unwrap().forward(&f5.upsample_nearest2d(2)?)?;
        let f3 = adapter.up3.as_ref().unwrap().forward(&f4.upsample_nearest2d(2)?)?;
        assert_close(&got.f5, &f5, 0., 0., "f5");
        assert_close(&got.f4, &f4, 1e-5, 1e-5, "f4");
        assert_close(&got.f3, &f3, 1e-5, 1e-5, "f3");
        Ok(())
    }

    #[test]
    fn object_prior_injector_amp_and_f16_dtype_alignment() {
        let cfg = tiny_disc_cfg(3);
        let inj_cpu = ObjectPriorInjector::new(&cfg, &mut Rng::seed(1401)).unwrap();
        let mut rng = Rng::seed(1402);
        {
            let _ng = no_grad();
            for (n, p) in inj_cpu.named_parameters() {
                if n.contains("spatial_proj.") || n.contains("cond_fc2.") {
                    p.copy_from(&Tensor::randn(p.dims(), 0.0, 0.25, &mut rng)).unwrap();
                }
            }
        }
        let spec = cfg.scale.spec();
        let ctx_cpu = OmniPerceptionContext {
            n3: Tensor::randn([2, spec.neck[0], 4, 4], 0.0, 0.5, &mut rng),
            n4: Tensor::randn([2, spec.neck[1], 2, 2], 0.0, 0.5, &mut rng),
            n5: Tensor::randn([2, spec.neck[2], 1, 1], 0.0, 0.5, &mut rng),
            s3: Tensor::rand_uniform([2, 3, 4, 4], 0.1, 0.9, &mut rng),
            s4: Tensor::rand_uniform([2, 3, 2, 2], 0.1, 0.9, &mut rng),
            s5: Tensor::rand_uniform([2, 3, 1, 1], 0.1, 0.9, &mut rng),
            delta_n3: Tensor::randn([2, spec.neck[0], 4, 4], 0.0, 0.4, &mut rng),
            scene_vec: Tensor::randn([2, 2 * spec.encoder[5]], 0.0, 0.5, &mut rng),
        };
        let (sp_ac, cd_ac) = with_autocast(true, || inj_cpu.forward(&ctx_cpu).unwrap());
        assert_eq!((sp_ac.dtype(), cd_ac.dtype()), (DType::F32, DType::F32));

        let Some(dev) = gpu() else { return };
        let mut inj_g = ObjectPriorInjector::new(&cfg, &mut Rng::seed(1401)).unwrap();
        {
            let _ng = no_grad();
            for ((_, a), (_, b)) in inj_cpu.named_parameters().into_iter().zip(inj_g.named_parameters()) {
                b.copy_from(&a).unwrap();
            }
        }
        inj_g.to_device(dev).unwrap();
        let ctx_to = |dt: DType, req: bool| {
            ctx_cpu
                .try_map(|t| {
                    let x = t.detach().to_device(dev)?.to_dtype(dt)?;
                    Ok(if req { x.requires_grad_() } else { x })
                })
                .unwrap()
        };
        let sq_loss = |sp: &Tensor, cd: &Tensor, scale: f32| {
            let l = sp
                .to_dtype(DType::F32)
                .unwrap()
                .square()
                .unwrap()
                .mean_all()
                .unwrap()
                .add(&cd.to_dtype(DType::F32).unwrap().square().unwrap().mean_all().unwrap())
                .unwrap();
            (if scale != 1.0 { l.mul_scalar(scale).unwrap() } else { l }).backward().unwrap()
        };

        let check_close = |got: &Tensor, want: &Tensor, tol: f32, label: &str| {
            let (g, w) = (to_cpu_f32(got), to_cpu_f32(want));
            assert_eq!(g.len(), w.len(), "{label} len");
            for (i, (&a, &b)) in g.iter().zip(&w).enumerate() {
                assert!(a.is_finite() && (a - b).abs() <= tol * (1.0 + b.abs()), "{label}[{i}]: {a} vs {b}");
            }
        };
        let (sp_c, cd_c) = inj_cpu.forward(&ctx_cpu).unwrap();
        let g_c = sq_loss(&sp_c, &cd_c, 1.0);
        let (sp_g32, cd_g32) = inj_g.forward(&ctx_to(DType::F32, true)).unwrap();
        check_close(&sp_g32, &sp_c, 1e-4, "gpu f32 sp");
        check_close(&cd_g32, &cd_c, 1e-4, "gpu f32 cd");
        let g_g32 = sq_loss(&sp_g32, &cd_g32, 1.0);
        for ((name, pc), (_, pg)) in inj_cpu.named_parameters().into_iter().zip(inj_g.named_parameters()) {
            check_close(g_g32.get(&pg).unwrap(), g_c.get(&pc).unwrap(), 1e-3, &format!("grad {name}"));
        }

        if !folo_core::backend::computes_f16(dev) {
            return;
        }
        let (sp_amp, cd_amp) = with_autocast(true, || inj_g.forward(&ctx_to(DType::F16, true)).unwrap());
        assert_eq!((sp_amp.dtype(), cd_amp.dtype()), (DType::F16, DType::F16));
        check_close(&sp_amp, &sp_c, 3e-2, "gpu amp sp");
        check_close(&cd_amp, &cd_c, 3e-2, "gpu amp cd");
        let g_amp = sq_loss(&sp_amp, &cd_amp, 65_536.0);
        let mut any_nonzero = false;
        for (_, p) in inj_g.named_parameters() {
            let g = g_amp.get(&p).unwrap();
            assert_eq!(g.dtype(), DType::F32);
            let vals = to_cpu_f32(g);
            assert!(vals.iter().all(|v| v.is_finite()));
            any_nonzero |= vals.iter().any(|v| v.abs() > 0.0);
        }
        assert!(any_nonzero, "AMP object-prior gradients must not all be zero");
        let (sp_mix, cd_mix) = {
            let _ng = no_grad();
            inj_g.forward(&ctx_to(DType::F16, false)).unwrap()
        };
        assert_eq!((sp_mix.dtype(), cd_mix.dtype()), (DType::F32, DType::F32));
        inj_g.to_dtype(DType::F16).unwrap();
        let (sp_f16, cd_f16) = {
            let _ng = no_grad();
            inj_g.forward(&ctx_to(DType::F32, false)).unwrap()
        };
        assert_eq!((sp_f16.dtype(), cd_f16.dtype()), (DType::F16, DType::F16));
        check_close(&sp_f16, &sp_c, 3e-2, "gpu f16 sp");
        check_close(&cd_f16, &cd_c, 3e-2, "gpu f16 cd");
    }

    #[test]
    fn object_prior_injector_normalize_scene_prior_scale_invariance_and_grads() {
        let base_cfg = tiny_disc_cfg(3);
        let norm_cfg = base_cfg.clone().with_normalize_scene_prior(true);
        assert!(!base_cfg.same_architecture(&norm_cfg));

        let inj_raw = ObjectPriorInjector::new(&base_cfg, &mut Rng::seed(1501)).unwrap();
        let inj_norm = ObjectPriorInjector::new(&norm_cfg, &mut Rng::seed(1501)).unwrap();
        assert!(!inj_raw.normalize_scene_prior() && inj_norm.normalize_scene_prior());
        // Zero new parameters.
        assert_eq!(inj_raw.num_parameters(), inj_norm.num_parameters());

        // Step-0 zero-init invariant preserved when normalize_scene_prior = true.
        let mut rng = Rng::seed(1502);
        let spec = norm_cfg.scale.spec();
        let ctx_1x = OmniPerceptionContext {
            n3: Tensor::randn([2, spec.neck[0], 4, 4], 0.0, 0.5, &mut rng),
            n4: Tensor::randn([2, spec.neck[1], 2, 2], 0.0, 0.8, &mut rng),
            n5: Tensor::randn([2, spec.neck[2], 1, 1], 0.0, 0.8, &mut rng),
            s3: Tensor::rand_uniform([2, 3, 4, 4], 0.1, 0.9, &mut rng),
            s4: Tensor::rand_uniform([2, 3, 2, 2], 0.1, 0.9, &mut rng),
            s5: Tensor::rand_uniform([2, 3, 1, 1], 0.1, 0.9, &mut rng),
            delta_n3: Tensor::randn([2, spec.neck[0], 4, 4], 0.0, 0.4, &mut rng),
            scene_vec: Tensor::randn([2, 2 * spec.encoder[5]], 0.0, 0.8, &mut rng),
        };
        let (sp0, cd0) = inj_norm.forward(&ctx_1x).unwrap();
        assert!(to_cpu_f32(&sp0).iter().all(|&v| v == 0.0));
        assert!(to_cpu_f32(&cd0).iter().all(|&v| v == 0.0));

        // Perturb zero-inits identically on both injectors so cond_delta is non-trivial.
        {
            let _ng = no_grad();
            for ((n, pa), (_, pb)) in inj_raw.named_parameters().into_iter().zip(inj_norm.named_parameters())
            {
                if n.contains("spatial_proj.") || n.contains("cond_fc2.") {
                    let w = Tensor::randn(pa.dims(), 0.0, 0.3, &mut rng);
                    pa.copy_from(&w).unwrap();
                    pb.copy_from(&w).unwrap();
                }
            }
        }

        // 2x positive scaling of n4, n5, scene_vec.
        let ctx_2x = OmniPerceptionContext {
            n3: ctx_1x.n3.clone(),
            n4: ctx_1x.n4.mul_scalar(2.0).unwrap(),
            n5: ctx_1x.n5.mul_scalar(2.0).unwrap(),
            s3: ctx_1x.s3.clone(),
            s4: ctx_1x.s4.clone(),
            s5: ctx_1x.s5.clone(),
            delta_n3: ctx_1x.delta_n3.clone(),
            scene_vec: ctx_1x.scene_vec.mul_scalar(2.0).unwrap(),
        };

        let (_, cd_raw_1x) = inj_raw.forward(&ctx_1x).unwrap();
        let (_, cd_raw_2x) = inj_raw.forward(&ctx_2x).unwrap();
        let raw_diff = crate::test_util::max_diff(&cd_raw_1x, &cd_raw_2x);
        assert!(raw_diff > 1e-2, "unnormalized injector should drift under 2x scale, got {raw_diff}");

        let (_, cd_norm_1x) = inj_norm.forward(&ctx_1x).unwrap();
        let (_, cd_norm_2x) = inj_norm.forward(&ctx_2x).unwrap();
        let norm_diff = crate::test_util::max_diff(&cd_norm_1x, &cd_norm_2x);
        assert!(
            norm_diff < 1e-5,
            "normalize_scene_prior=true must be scale-invariant (<1e-5), got {norm_diff}"
        );

        // Finite gradients on both parameters and inputs (including exact-zero scene_vec).
        let ctx_grad = ctx_1x.try_map(|t| Ok(t.detach().requires_grad_())).unwrap();
        let (sp_g, cd_g) = inj_norm.forward(&ctx_grad).unwrap();
        let loss = sp_g
            .square()
            .unwrap()
            .mean_all()
            .unwrap()
            .add(&cd_g.square().unwrap().mean_all().unwrap())
            .unwrap();
        let grads = loss.backward().unwrap();
        for (name, p) in inj_norm.named_parameters() {
            let g = to_cpu_f32(grads.get(&p).unwrap());
            assert!(g.iter().all(|v| v.is_finite()), "non-finite param grad for {name}");
        }
        for (name, t) in [("n4", &ctx_grad.n4), ("n5", &ctx_grad.n5), ("scene_vec", &ctx_grad.scene_vec)] {
            let g = to_cpu_f32(grads.get(t).unwrap());
            assert!(
                g.iter().all(|v| v.is_finite()) && g.iter().any(|v| v.abs() > 0.0),
                "expected finite non-zero input grad for {name}"
            );
        }

        // Exact-zero inputs remain finite in forward and backward.
        let ctx_zero = OmniPerceptionContext {
            n4: Tensor::zeros(ctx_1x.n4.dims()).requires_grad_(),
            n5: Tensor::zeros(ctx_1x.n5.dims()).requires_grad_(),
            scene_vec: Tensor::zeros(ctx_1x.scene_vec.dims()).requires_grad_(),
            ..ctx_1x.clone()
        };
        let (_, cd_z) = inj_norm.forward(&ctx_zero).unwrap();
        assert!(to_cpu_f32(&cd_z).iter().all(|v| v.is_finite()));
        let gz = cd_z.square().unwrap().mean_all().unwrap().backward().unwrap();
        assert!(to_cpu_f32(gz.get(&ctx_zero.scene_vec).unwrap()).iter().all(|v| v.is_finite()));
    }
}

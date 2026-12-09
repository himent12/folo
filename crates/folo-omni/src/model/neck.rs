//! GroupNorm + SiLU SPD-PAN neck ([`OmniNeck`]) and zero-init content-adaptive
//! World → Vision [`PredictiveFusionGate`].

use folo_core::rng::Rng;
use folo_core::{DType, Tensor, is_grad_enabled};
use folo_nn::{Conv2d, Conv2dConfig, Forward, Module, TensorKind, init};
use folo_vision::model::v2::space_to_depth_2x2;

use super::bridge::FuturePyramid;
use super::encoder::{NeckInputs, PerceptionPyramid};
use super::ops::{ConvGnSilu, GnResBlock, match_dtype, upsample_to};
use crate::config::OmniModelConfig;
use crate::error::{OmniError, Result};

/// Multi-scale detection features emitted by [`OmniNeck`] (or fused by [`PredictiveFusionGate`]).
#[derive(Debug, Clone)]
pub struct OmniNeckFeatures {
    /// Stride-8 detection & object-prior features `[B, neck_c3, H/8, W/8]`.
    pub n3: Tensor,
    /// Stride-16 detection features `[B, neck_c4, H/16, W/16]`.
    pub n4: Tensor,
    /// Stride-32 detection features `[B, neck_c5, H/32, W/32]`.
    pub n5: Tensor,
}

impl OmniNeckFeatures {
    /// Borrow all three levels in `[n3, n4, n5]` order.
    pub fn as_array(&self) -> [&Tensor; 3] {
        [&self.n3, &self.n4, &self.n5]
    }
}

/// GroupNorm + SiLU PAN-FPN neck with lossless `SPD-P2 -> P3` cross-scale injection
/// (inspired by FOLO v2-Iso).
pub struct OmniNeck {
    /// Top-down P4 fusion projection `cat[up(p5), p4] -> nc4`.
    pub td4_proj: ConvGnSilu,
    /// Top-down P4 refinement residual block.
    pub td4_res: GnResBlock,
    /// Lossless `space_to_depth_2x2(s2)` projection `4 * c2 -> c2`.
    pub p2_proj: ConvGnSilu,
    /// Top-down P3 fusion projection `cat[up(td4), p3, p2_spd] -> nc3`.
    pub out3_proj: ConvGnSilu,
    /// P3 refinement residual block.
    pub out3_res: GnResBlock,
    /// Bottom-up stride-2 `n3 -> H/16`.
    pub down3: ConvGnSilu,
    /// Bottom-up P4 fusion projection `cat[down3, td4] -> nc4`.
    pub out4_proj: ConvGnSilu,
    /// P4 refinement residual block.
    pub out4_res: GnResBlock,
    /// Bottom-up stride-2 `n4 -> H/32`.
    pub down4: ConvGnSilu,
    /// Bottom-up P5 fusion projection `cat[down4, p5] -> nc5`.
    pub out5_proj: ConvGnSilu,
    /// P5 refinement residual block.
    pub out5_res: GnResBlock,
}

impl OmniNeck {
    /// Construct an [`OmniNeck`] matching `config`.
    pub fn new(config: &OmniModelConfig, rng: &mut Rng) -> Result<Self> {
        let spec = config.scale.spec();
        let [_, _, c2, c3, c4, c5] = spec.encoder;
        let [nc3, nc4, nc5] = spec.neck;
        let groups = spec.groups;

        let td4_proj = ConvGnSilu::new(c5 + c4, nc4, 1, 1, 0, groups, rng)?;
        let td4_res = GnResBlock::new(nc4, nc4, groups, rng)?;

        let p2_proj = ConvGnSilu::new(4 * c2, c2, 1, 1, 0, groups, rng)?;
        let out3_proj = ConvGnSilu::new(nc4 + c3 + c2, nc3, 1, 1, 0, groups, rng)?;
        let out3_res = GnResBlock::new(nc3, nc3, groups, rng)?;

        let down3 = ConvGnSilu::new(nc3, nc3, 3, 2, 1, groups, rng)?;
        let out4_proj = ConvGnSilu::new(nc3 + nc4, nc4, 1, 1, 0, groups, rng)?;
        let out4_res = GnResBlock::new(nc4, nc4, groups, rng)?;

        let down4 = ConvGnSilu::new(nc4, nc4, 3, 2, 1, groups, rng)?;
        let out5_proj = ConvGnSilu::new(nc4 + c5, nc5, 1, 1, 0, groups, rng)?;
        let out5_res = GnResBlock::new(nc5, nc5, groups, rng)?;

        Ok(Self {
            td4_proj,
            td4_res,
            p2_proj,
            out3_proj,
            out3_res,
            down3,
            out4_proj,
            out4_res,
            down4,
            out5_proj,
            out5_res,
        })
    }

    /// Run only the top-down stage (`td4_proj`, `td4_res`, `p2_proj`, `out3_proj`, `out3_res`)
    /// on explicit `(s2, p3, p4, p5)` feature maps, returning `(n3, td4)` without executing the
    /// bottom-up `down3/out4/down4/out5` path.
    fn forward_top_down_levels(
        &self,
        s2: &Tensor,
        p3: &Tensor,
        p4: &Tensor,
        p5: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let (_, _, h4, w4) = p4.dims4()?;
        let (_, _, h3, w3) = p3.dims4()?;

        let td4 = {
            let up5 = upsample_to(p5, [h4, w4])?;
            let up5_dt = up5.dtype();
            let td4_cat = Tensor::cat(&[up5, match_dtype(p4, up5_dt)?], 1)?;
            self.td4_res.forward(&self.td4_proj.forward(&td4_cat)?)?
        };
        let p2_spd = self.p2_proj.forward(&space_to_depth_2x2(s2)?)?;
        let up4 = upsample_to(&td4, [h3, w3])?;
        let up4_dt = up4.dtype();
        let out3_cat = Tensor::cat(&[up4, match_dtype(p3, up4_dt)?, match_dtype(&p2_spd, up4_dt)?], 1)?;
        let n3 = self.out3_res.forward(&self.out3_proj.forward(&out3_cat)?)?;
        Ok((n3, td4))
    }

    /// Run only the top-down stage (`td4_proj`, `td4_res`, `p2_proj`, `out3_proj`, `out3_res`),
    /// returning `(n3, td4)` without executing the bottom-up `down3/out4/down4/out5` path.
    fn forward_top_down(&self, pyr: &PerceptionPyramid) -> Result<(Tensor, Tensor)> {
        self.forward_top_down_levels(&pyr.s2, &pyr.p3, &pyr.p4, &pyr.p5)
    }

    /// Run only the bottom-up stage (`down3`, `out4_proj`, `out4_res`, `down4`, `out5_proj`,
    /// `out5_res`) from `(n3, td4, p5)`, returning `(n4, n5)`.
    fn forward_bottom_up(&self, n3: &Tensor, td4: &Tensor, p5: &Tensor) -> Result<(Tensor, Tensor)> {
        let d3 = self.down3.forward(n3)?;
        let d3_dt = d3.dtype();
        let out4_cat = Tensor::cat(&[d3, match_dtype(td4, d3_dt)?], 1)?;
        let n4 = self.out4_res.forward(&self.out4_proj.forward(&out4_cat)?)?;

        let d4 = self.down4.forward(&n4)?;
        let d4_dt = d4.dtype();
        let out5_cat = Tensor::cat(&[d4, match_dtype(p5, d4_dt)?], 1)?;
        let n5 = self.out5_res.forward(&self.out5_proj.forward(&out5_cat)?)?;
        Ok((n4, n5))
    }

    fn forward_levels(&self, s2: &Tensor, p3: &Tensor, p4: &Tensor, p5: &Tensor) -> Result<OmniNeckFeatures> {
        let (n3, td4) = self.forward_top_down_levels(s2, p3, p4, p5)?;
        let (n4, n5) = self.forward_bottom_up(&n3, &td4, p5)?;
        Ok(OmniNeckFeatures { n3, n4, n5 })
    }

    /// Fuse [`PerceptionPyramid`] `(s2, p3, p4, p5)` into [`OmniNeckFeatures`] `{ n3, n4, n5 }`.
    pub fn forward(&self, pyr: &PerceptionPyramid) -> Result<OmniNeckFeatures> {
        self.forward_levels(&pyr.s2, &pyr.p3, &pyr.p4, &pyr.p5)
    }

    /// Fuse compact [`NeckInputs`] `(s2, p3, p4, p5)` into [`OmniNeckFeatures`] `{ n3, n4, n5 }`.
    pub(crate) fn forward_from_inputs(&self, pyr: &NeckInputs) -> Result<OmniNeckFeatures> {
        self.forward_levels(&pyr.s2, &pyr.p3, &pyr.p4, &pyr.p5)
    }

    /// Compute only the stride-8 `n3` neck feature map from [`NeckInputs`], skipping the
    /// bottom-up P4 (`down3`, `out4`) and P5 (`down4`, `out5`) stages when seeding `prev_n3`.
    pub(crate) fn forward_n3_only(&self, pyr: &NeckInputs) -> Result<Tensor> {
        Ok(self.forward_top_down_levels(&pyr.s2, &pyr.p3, &pyr.p4, &pyr.p5)?.0)
    }

    /// Compute only stride-8 `n3` features (`td4_proj`, `td4_res`, `p2_proj`, `out3_proj`,
    /// `out3_res`), skipping the bottom-up `down3/out4/down4/out5` stages.
    ///
    /// Bit-identical to `self.forward(pyr)?.n3` while avoiding all `n4`/`n5` compute and memory.
    pub fn forward_p3_only(&self, pyr: &PerceptionPyramid) -> Result<Tensor> {
        Ok(self.forward_top_down(pyr)?.0)
    }

    /// Given a stacked `[c_prev (0..prev_len), c_last (prev_len..prev_len+batch)]`
    /// [`PerceptionPyramid`], run the top-down stage once across all `prev_len + batch` rows and
    /// the bottom-up `n4`/`n5` stage ONLY on the trailing `batch` `c_last` rows, returning
    /// `(neck_last, n3_prev)`.
    pub(crate) fn forward_pair_offset_last_with_prev_n3(
        &self,
        pyr_pair: &PerceptionPyramid,
        prev_len: usize,
        batch: usize,
    ) -> Result<(OmniNeckFeatures, Tensor)> {
        let (n3_pair, td4_pair) = self.forward_top_down(pyr_pair)?;
        let n3_prev = n3_pair.narrow(0, 0, prev_len)?;
        let n3_last = n3_pair.narrow(0, prev_len, batch)?;
        let td4_last = td4_pair.narrow(0, prev_len, batch)?;
        let p5_last = pyr_pair.p5.narrow(0, prev_len, batch)?;
        let (n4_last, n5_last) = self.forward_bottom_up(&n3_last, &td4_last, &p5_last)?;
        Ok((OmniNeckFeatures { n3: n3_last, n4: n4_last, n5: n5_last }, n3_prev))
    }

    /// Given a stacked `[c_prev (0..batch), c_last (batch..2*batch)]` [`PerceptionPyramid`], run
    /// the top-down stage once across all `2 * batch` rows and the bottom-up `n4`/`n5` stage ONLY
    /// on the `batch` `c_last` rows, returning `(neck_last, n3_prev)`.
    ///
    /// Because [`OmniNeck`] uses pure GroupNorm + SiLU (strictly per-sample independent), this is
    /// mathematically bit-identical to running full [`Self::forward`] on all `2 * batch` rows and
    /// discarding `c_prev`'s `n4`/`n5` while halving bottom-up neck compute and autograd memory.
    pub(crate) fn forward_pair_last_with_prev_n3(
        &self,
        pyr_pair: &PerceptionPyramid,
        batch: usize,
    ) -> Result<(OmniNeckFeatures, Tensor)> {
        self.forward_pair_offset_last_with_prev_n3(pyr_pair, batch, batch)
    }

    /// Compact [`NeckInputs`] variant of [`Self::forward_pair_last_with_prev_n3`]: runs the
    /// top-down stage across all `2 * batch` rows and the bottom-up `n4`/`n5` stage ONLY on the
    /// trailing `batch` `c_last` rows.
    pub(crate) fn forward_pair_inputs_last_with_prev_n3(
        &self,
        pyr_pair: &NeckInputs,
        batch: usize,
    ) -> Result<(OmniNeckFeatures, Tensor)> {
        let (n3_pair, td4_pair) =
            self.forward_top_down_levels(&pyr_pair.s2, &pyr_pair.p3, &pyr_pair.p4, &pyr_pair.p5)?;
        let n3_prev = n3_pair.narrow(0, 0, batch)?;
        let n3_last = n3_pair.narrow(0, batch, batch)?;
        let td4_last = td4_pair.narrow(0, batch, batch)?;
        let p5_last = pyr_pair.p5.narrow(0, batch, batch)?;
        let (n4_last, n5_last) = self.forward_bottom_up(&n3_last, &td4_last, &p5_last)?;
        Ok((OmniNeckFeatures { n3: n3_last, n4: n4_last, n5: n5_last }, n3_prev))
    }
}

impl Module for OmniNeck {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("td4_proj", &self.td4_proj);
        f("td4_res", &self.td4_res);
        f("p2_proj", &self.p2_proj);
        f("out3_proj", &self.out3_proj);
        f("out3_res", &self.out3_res);
        f("down3", &self.down3);
        f("out4_proj", &self.out4_proj);
        f("out4_res", &self.out4_res);
        f("down4", &self.down4);
        f("out5_proj", &self.out5_proj);
        f("out5_res", &self.out5_res);
    }
}

/// One level of [`PredictiveFusionGate`]:
///
/// ```text
/// gate  = sigmoid(Conv1x1(cat[n_l, f_l, |n_l - f_l|]))
/// fused = n_l + gamma_l * gate * (f_l - n_l)
/// ```
///
/// `gamma_l` is a zero-initialised `[1, C_l, 1, 1]` learnable parameter, so at step 0
/// `fused == n_l` bit-identically and gradients flow cleanly into `gamma_l`, `gate`, and `f_l`.
pub struct PredictiveFusionLevel {
    /// Content-adaptive gate projection `Conv1x1(3 * C_l -> C_l)`.
    pub gate_conv: Conv2d,
    /// Zero-initialised per-channel residual scale `[1, C_l, 1, 1]`.
    pub gamma: Tensor,
    channels: usize,
}

impl PredictiveFusionLevel {
    /// Construct one gated fusion level for `channels` channels.
    pub fn new(channels: usize, rng: &mut Rng) -> Result<Self> {
        let gate_conv = Conv2d::try_new(Conv2dConfig::new(3 * channels, channels, 1).padding(0), rng)?;
        if let Some(b) = gate_conv.bias.as_ref() {
            init::constant_(b, -1.0)?;
        }
        let gamma = Tensor::zeros([1, channels, 1, 1]).requires_grad_();
        Ok(Self { gate_conv, gamma, channels })
    }

    /// Blend current neck feature `n` with world-predicted prior `f` (identical `[B, C, H, W]` shapes).
    pub fn forward(&self, n: &Tensor, f: &Tensor) -> Result<Tensor> {
        let (bn, cn, hn, wn) = n.dims4().map_err(|_| {
            OmniError::Invalid(format!("PredictiveFusionLevel: expected NCHW neck feat, got {:?}", n.dims()))
        })?;
        let (bf, cf, hf, wf) = f.dims4().map_err(|_| {
            OmniError::Invalid(format!(
                "PredictiveFusionLevel: expected NCHW future feat, got {:?}",
                f.dims()
            ))
        })?;
        if cn != self.channels || (bn, cn, hn, wn) != (bf, cf, hf, wf) {
            return Err(OmniError::Invalid(format!(
                "PredictiveFusionLevel: neck {:?} and future {:?} must both have {} channels and identical shapes",
                n.dims(),
                f.dims(),
                self.channels
            )));
        }
        let f_c = match_dtype(f, n.dtype())?;
        let diff = f_c.sub(n)?;
        let abs_diff = diff.abs()?;
        let joined = Tensor::cat(&[n.clone(), f_c, abs_diff], 1)?;
        let gate = self.gate_conv.forward(&joined)?.sigmoid()?;

        // Mirror `PeakSuppress::apply`: keep `n + gamma * gate * diff` in F32 under AMP autocast
        // (or mixed dtype) so `sum_to([1, C, 1, 1])` gradients on `gamma` never overflow `F16` under
        // `GradScaler(65536.0)`.
        let dt = gate.dtype();
        let under_autocast = folo_core::autocast_dtype().is_some();
        let upcast = (under_autocast && is_grad_enabled()) || self.gamma.dtype() != dt;
        let target_dt = if upcast { DType::F32 } else { dt };

        let n_c = match_dtype(n, target_dt)?;
        let gate_c = match_dtype(&gate, target_dt)?;
        let diff_c = match_dtype(&diff, target_dt)?;
        let gamma_c = match_dtype(&self.gamma, target_dt)?;
        let out = n_c.add(&gamma_c.mul(&gate_c)?.mul(&diff_c)?)?;
        if upcast && (!under_autocast || !is_grad_enabled()) && dt != DType::F32 {
            match_dtype(&out, dt)
        } else {
            Ok(out)
        }
    }
}

impl Module for PredictiveFusionLevel {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        f("gamma", &self.gamma, TensorKind::Parameter);
    }

    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("gate_conv", &self.gate_conv);
    }
}

/// 3-level World → Vision gated residual fusion blending [`OmniNeckFeatures`] `{ n3, n4, n5 }`
/// with world-predicted [`FuturePyramid`] `{ f3, f4, f5 }`.
pub struct PredictiveFusionGate {
    /// Stride-8 (P3) fusion gate.
    pub p3: PredictiveFusionLevel,
    /// Stride-16 (P4) fusion gate.
    pub p4: PredictiveFusionLevel,
    /// Stride-32 (P5) fusion gate.
    pub p5: PredictiveFusionLevel,
}

impl PredictiveFusionGate {
    /// Construct a 3-level [`PredictiveFusionGate`] for neck widths `[nc3, nc4, nc5]`.
    pub fn new(neck_channels: [usize; 3], rng: &mut Rng) -> Result<Self> {
        Ok(Self {
            p3: PredictiveFusionLevel::new(neck_channels[0], rng)?,
            p4: PredictiveFusionLevel::new(neck_channels[1], rng)?,
            p5: PredictiveFusionLevel::new(neck_channels[2], rng)?,
        })
    }

    /// Fuse current [`OmniNeckFeatures`] with a world-predicted [`FuturePyramid`].
    pub fn forward(&self, neck: &OmniNeckFeatures, prior: &FuturePyramid) -> Result<OmniNeckFeatures> {
        Ok(OmniNeckFeatures {
            n3: self.p3.forward(&neck.n3, &prior.f3)?,
            n4: self.p4.forward(&neck.n4, &prior.f4)?,
            n5: self.p5.forward(&neck.n5, &prior.f5)?,
        })
    }
}

impl Module for PredictiveFusionGate {
    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("p3", &self.p3);
        f("p4", &self.p4);
        f("p5", &self.p5);
    }
}

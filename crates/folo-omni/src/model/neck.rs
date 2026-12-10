//! GroupNorm + SiLU SPD-PAN neck ([`OmniNeck`]) and zero-init content-adaptive
//! World → Vision [`PredictiveFusionGate`].

use folo_core::rng::Rng;
use folo_core::{DType, NormAct, Tensor, UnaryOp, is_grad_enabled};
use folo_nn::{Conv2d, Conv2dConfig, Forward, Module, TensorKind, init};
use folo_vision::model::v2::space_to_depth_2x2;

use super::bridge::FuturePyramid;
use super::encoder::{NeckInputs, PerceptionPyramid};
use super::ops::{ConvGnSilu, GnResBlock, match_dtype, upsample_to};
use crate::config::OmniModelConfig;
use crate::error::{OmniError, Result};

/// Run `Conv1x1(cat(xs, 1), w, bias)` reading `xs` in place without materialising
/// `Tensor::cat(xs, 1)` on GPU via [`Tensor::conv2d_act_cat`] when `xs.len() >= 2`, while using
/// explicit concatenation on CPU so `grad` and `no_grad` passes stay bit-identical across CPU ISAs.
#[inline]
fn conv_linear_cat(
    xs: &[&Tensor],
    weight: &Tensor,
    bias: Option<&Tensor>,
    p: &folo_core::Conv2dParams,
) -> Result<Tensor> {
    if xs.len() == 1 {
        return Ok(xs[0].conv2d_with(weight, bias, p)?);
    }
    if xs[0].device().is_gpu() {
        Ok(Tensor::conv2d_act_cat(xs, weight, bias, p, None)?)
    } else {
        let cat = Tensor::cat(xs, 1)?;
        Ok(cat.conv2d_with(weight, bias, p)?)
    }
}

/// Run `SiLU(GroupNorm(conv2d_cat(xs)))`, reading `xs` in place without materialising
/// `Tensor::cat(xs, 1)` on GPU via [`Tensor::conv2d_act_cat`], while using explicit concatenation
/// on CPU so `grad` and `no_grad` passes stay bit-identical across CPU ISAs.
#[inline]
fn conv_gn_silu_cat(layer: &ConvGnSilu, xs: &[&Tensor]) -> Result<Tensor> {
    if xs.first().is_some_and(|x| x.device().is_gpu()) {
        let p = layer.conv.config().params();
        let h = Tensor::conv2d_act_cat(xs, &layer.conv.weight, layer.conv.bias.as_ref(), &p, None)?;
        Ok(layer.norm.forward_act(&h, NormAct::Silu)?)
    } else {
        let cat = Tensor::cat(xs, 1)?;
        layer.forward(&cat)
    }
}

/// Algebraically commute `Conv1x1` ahead of nearest-neighbor `upsample_to`:
///
/// ```text
/// SiLU(GroupNorm(Conv1x1(cat[upsample_to(lo, target_hw), hi...], [W_lo, W_hi], bias)))
///   == SiLU(GroupNorm(upsample_to(Conv1x1(lo, W_lo, None), target_hw) + Conv1x1(cat(hi...), W_hi, bias)))
/// ```
///
/// Runs `Conv1x1(lo, W_lo)` at `lo`'s coarser spatial grid (4× fewer MACs on 2× upsamples) and
/// applies `GroupNorm + SiLU` strictly AFTER summing the two linear branches.
fn conv_gn_silu_up_split(
    layer: &ConvGnSilu,
    lo: &Tensor,
    hi: &[&Tensor],
    target_hw: [usize; 2],
) -> Result<Tensor> {
    let (b, c_lo, h_lo, w_lo) = lo.dims4()?;
    let [th, tw] = target_hw;
    let cfg = layer.conv.config();
    let dev = lo.device();
    // On GPU, tiny spatial grids (`B * th * tw < 512`, e.g. `64x64 B=1` where `p4` is 4×4 and
    // `p3` is 8×8) are dispatch-latency bound so fused `conv2d_act_cat` (2 dispatches) beats
    // splitting into two convs + add (6 dispatches); at larger grids (`256x256` or `B=16`) and
    // on CPU, hoisting `Conv1x1(lo)` before `upsample_to` cuts coarse-branch MACs by 4×.
    let gpu_worth_splitting = !dev.is_gpu() || b.saturating_mul(th).saturating_mul(tw) >= 512;
    let can_split = gpu_worth_splitting
        && !hi.is_empty()
        && (th > h_lo || tw > w_lo)
        && cfg.kernel == 1
        && cfg.stride == 1
        && cfg.padding == 0
        && cfg.dilation == 1
        && cfg.groups == 1
        && c_lo > 0
        && c_lo < cfg.in_channels;
    if !can_split {
        let up = upsample_to(lo, target_hw)?;
        let up_dt = up.dtype();
        let mut parts = Vec::with_capacity(1 + hi.len());
        parts.push(up);
        for &h in hi {
            parts.push(match_dtype(h, up_dt)?);
        }
        let refs: Vec<&Tensor> = parts.iter().collect();
        return conv_gn_silu_cat(layer, &refs);
    }

    let p = cfg.params();
    let (w_src, b_src) = if !is_grad_enabled()
        && folo_core::autocast_dtype() == Some(DType::F16)
        && layer.conv.weight.dtype() == DType::F32
        && !dev.is_cpu()
        && folo_core::backend::computes_f16(dev)
    {
        (layer.conv.weight.to_f16_cached()?, layer.conv.bias.as_ref().map(Tensor::to_f16_cached).transpose()?)
    } else {
        (layer.conv.weight.clone(), layer.conv.bias.clone())
    };
    let w_lo = w_src.narrow(1, 0, c_lo)?;
    let w_hi = w_src.narrow(1, c_lo, cfg.in_channels - c_lo)?;

    let lo_proj = lo.conv2d_with(&w_lo, None, &p)?;
    let up_proj = upsample_to(&lo_proj, target_hw)?;

    let hi_dt = up_proj.dtype();
    let hi_cast: Vec<Tensor> = hi.iter().map(|h| match_dtype(h, hi_dt)).collect::<Result<_>>()?;
    let hi_refs: Vec<&Tensor> = hi_cast.iter().collect();
    let hi_proj = conv_linear_cat(&hi_refs, &w_hi, b_src.as_ref(), &p)?;
    let hi_proj = match_dtype(&hi_proj, up_proj.dtype())?;
    let summed = up_proj.add(&hi_proj)?;
    Ok(layer.norm.forward_act(&summed, NormAct::Silu)?)
}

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

    /// Algebraically fold `SPD(2×2) + Conv1×1(4 * c2 -> c_out)` into a single stride-2 `2×2`
    /// convolution (`s2.conv2d(w_2x2, bias, stride=2, pad=0)`) when `s2` has even spatial dims,
    /// matching `space_to_depth_2x2`'s `[tl (0,0), tr (0,1), bl (1,0), br (1,1)]` channel ordering
    /// (`w.reshape([c_out, 2, 2, c2]).permute([0, 3, 1, 2])`).
    fn forward_p2_proj(&self, s2: &Tensor) -> Result<Tensor> {
        let (_, c2, h2, w2) = s2.dims4()?;
        let cfg = self.p2_proj.conv.config();
        if h2 >= 2
            && w2 >= 2
            && h2.is_multiple_of(2)
            && w2.is_multiple_of(2)
            && cfg.kernel == 1
            && cfg.stride == 1
            && cfg.padding == 0
            && cfg.dilation == 1
            && cfg.groups == 1
            && cfg.in_channels == 4 * c2
            && self.p2_proj.conv.weight.is_contiguous()
        {
            let w_2x2 =
                self.p2_proj.conv.weight.reshape([cfg.out_channels, 2, 2, c2])?.permute([0, 3, 1, 2])?;
            let h = s2.conv2d(&w_2x2, self.p2_proj.conv.bias.as_ref(), 2, 0, 1, 1)?;
            Ok(self.p2_proj.norm.forward_act(&h, NormAct::Silu)?)
        } else {
            self.p2_proj.forward(&space_to_depth_2x2(s2)?)
        }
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

        let td4 = self.td4_res.forward(&conv_gn_silu_up_split(&self.td4_proj, p5, &[p4], [h4, w4])?)?;
        let p2_spd = self.forward_p2_proj(s2)?;
        let n3 = self.out3_res.forward(&conv_gn_silu_up_split(
            &self.out3_proj,
            &td4,
            &[p3, &p2_spd],
            [h3, w3],
        )?)?;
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
        let td4_c = match_dtype(td4, d3.dtype())?;
        let n4 = self.out4_res.forward(&conv_gn_silu_cat(&self.out4_proj, &[&d3, &td4_c])?)?;

        let d4 = self.down4.forward(&n4)?;
        let p5_c = match_dtype(p5, d4.dtype())?;
        let n5 = self.out5_res.forward(&conv_gn_silu_cat(&self.out5_proj, &[&d4, &p5_c])?)?;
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
        let gate = if n.device().is_gpu() {
            let gate_p = self.gate_conv.config().params();
            Tensor::conv2d_act_cat(
                &[n, &f_c, &abs_diff],
                &self.gate_conv.weight,
                self.gate_conv.bias.as_ref(),
                &gate_p,
                Some(UnaryOp::Sigmoid),
            )?
        } else {
            let joined = Tensor::cat(&[n, &f_c, &abs_diff], 1)?;
            self.gate_conv.forward(&joined)?.sigmoid()?
        };

        // Keep `n + gamma * gate * diff` in F32 under AMP autocast (or mixed dtype) so
        // `sum_to([1, C, 1, 1])` gradients on `gamma` never overflow `F16` under
        // `GradScaler(65536.0)`, then cast the fused feature map back to `dt` (`F16` under AMP)
        // so downstream `OmniDetectHead` stays in `F16` instead of running in `F32`.
        let dt = gate.dtype();
        let under_autocast = folo_core::autocast_dtype().is_some();
        let upcast = (under_autocast && is_grad_enabled()) || self.gamma.dtype() != dt;
        let target_dt = if upcast { DType::F32 } else { dt };

        let n_c = match_dtype(n, target_dt)?;
        let gate_c = match_dtype(&gate, target_dt)?;
        let diff_c = match_dtype(&diff, target_dt)?;
        let gamma_c = match_dtype(&self.gamma, target_dt)?;
        let out = n_c.add(&gamma_c.mul(&gate_c)?.mul(&diff_c)?)?;
        match_dtype(&out, dt)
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

#[cfg(test)]
mod tests {
    use folo_core::rng::Rng;
    use folo_core::{DType, Device, Tensor, no_grad, with_autocast};
    use folo_data::Image;
    use folo_nn::{Forward, Module};
    use folo_vision::model::v2::space_to_depth_2x2;
    use folo_vision::nms::NmsConfig;
    use folo_world::WorldActionConfig;

    use super::{OmniNeck, OmniNeckFeatures, PredictiveFusionGate, PredictiveFusionLevel};
    use crate::config::{OmniModelConfig, OmniScale};
    use crate::model::FoloOmniModel;
    use crate::model::bridge::FuturePyramid;
    use crate::model::encoder::PerceptionPyramid;
    use crate::model::ops::{match_dtype, upsample_to};

    fn gpu() -> Option<Device> {
        let ctx = folo_gpu::GpuContext::shared().ok()?;
        if ctx.summary().device_type == "Cpu" && std::env::var("FOLO_GPU_TEST_SOFTWARE").is_err() {
            return None;
        }
        folo_gpu::init().ok()
    }

    fn assert_bit_identical(got: &Tensor, want: &Tensor, label: &str) {
        assert_eq!(got.dims(), want.dims(), "{label}: shape mismatch");
        let g: Vec<u32> = got
            .to_dtype(DType::F32)
            .unwrap()
            .to_device(Device::Cpu)
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect();
        let w: Vec<u32> = want
            .to_dtype(DType::F32)
            .unwrap()
            .to_device(Device::Cpu)
            .unwrap()
            .to_vec::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect();
        assert_eq!(g, w, "{label}: not bit-identical");
    }

    fn assert_close(got: &Tensor, want: &Tensor, atol: f32, rtol: f32, label: &str) {
        assert_eq!(got.dims(), want.dims(), "{label}: shape mismatch");
        let g = got.to_dtype(DType::F32).unwrap().to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
        let w = want.to_dtype(DType::F32).unwrap().to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
        for (i, (&a, &b)) in g.iter().zip(&w).enumerate() {
            assert!(
                (a - b).abs() <= atol + rtol * b.abs(),
                "{label}[{i}]: got {a}, want {b} (atol={atol}, rtol={rtol})"
            );
        }
    }

    fn ref_neck_forward(neck: &OmniNeck, pyr: &PerceptionPyramid) -> OmniNeckFeatures {
        let (_, _, h4, w4) = pyr.p4.dims4().unwrap();
        let (_, _, h3, w3) = pyr.p3.dims4().unwrap();
        let up5 = upsample_to(&pyr.p5, [h4, w4]).unwrap();
        let td4_cat = Tensor::cat(&[up5.clone(), match_dtype(&pyr.p4, up5.dtype()).unwrap()], 1).unwrap();
        let td4 = neck.td4_res.forward(&neck.td4_proj.forward(&td4_cat).unwrap()).unwrap();
        let p2_spd = neck.p2_proj.forward(&space_to_depth_2x2(&pyr.s2).unwrap()).unwrap();
        let up4 = upsample_to(&td4, [h3, w3]).unwrap();
        let up4_dt = up4.dtype();
        let out3_cat = Tensor::cat(
            &[up4, match_dtype(&pyr.p3, up4_dt).unwrap(), match_dtype(&p2_spd, up4_dt).unwrap()],
            1,
        )
        .unwrap();
        let n3 = neck.out3_res.forward(&neck.out3_proj.forward(&out3_cat).unwrap()).unwrap();
        let d3 = neck.down3.forward(&n3).unwrap();
        let out4_cat = Tensor::cat(&[d3.clone(), match_dtype(&td4, d3.dtype()).unwrap()], 1).unwrap();
        let n4 = neck.out4_res.forward(&neck.out4_proj.forward(&out4_cat).unwrap()).unwrap();
        let d4 = neck.down4.forward(&n4).unwrap();
        let out5_cat = Tensor::cat(&[d4.clone(), match_dtype(&pyr.p5, d4.dtype()).unwrap()], 1).unwrap();
        let n5 = neck.out5_res.forward(&neck.out5_proj.forward(&out5_cat).unwrap()).unwrap();
        OmniNeckFeatures { n3, n4, n5 }
    }

    fn ref_fusion_level(lvl: &PredictiveFusionLevel, n: &Tensor, f: &Tensor) -> Tensor {
        let f_c = match_dtype(f, n.dtype()).unwrap();
        let diff = f_c.sub(n).unwrap();
        let joined = Tensor::cat(&[n.clone(), f_c, diff.abs().unwrap()], 1).unwrap();
        let gate = lvl.gate_conv.forward(&joined).unwrap().sigmoid().unwrap();
        n.add(&lvl.gamma.mul(&gate).unwrap().mul(&diff).unwrap()).unwrap()
    }

    fn make_pyr(b: usize, rng: &mut Rng) -> PerceptionPyramid {
        let [c0, c1, c2, c3, c4, c5] = OmniScale::TinyTest.spec().encoder;
        PerceptionPyramid {
            s0: Tensor::zeros([b, c0, 32, 32]),
            s1: Tensor::zeros([b, c1, 16, 16]),
            s2: Tensor::randn([b, c2, 8, 8], 0.0, 0.5, rng),
            p3: Tensor::randn([b, c3, 4, 4], 0.0, 0.5, rng),
            p4: Tensor::randn([b, c4, 2, 2], 0.0, 0.5, rng),
            p5: Tensor::randn([b, c5, 1, 1], 0.0, 0.5, rng),
            scene_vec: Tensor::zeros([b, 2 * c5]),
        }
    }

    fn pyr_to(pyr: &PerceptionPyramid, dev: Device, dt: DType, req: bool) -> PerceptionPyramid {
        let mv = |t: &Tensor| {
            let x = t.detach().to_device(dev).unwrap().to_dtype(dt).unwrap();
            if req { x.requires_grad_() } else { x }
        };
        PerceptionPyramid {
            s0: mv(&pyr.s0),
            s1: mv(&pyr.s1),
            s2: mv(&pyr.s2),
            p3: mv(&pyr.p3),
            p4: mv(&pyr.p4),
            p5: mv(&pyr.p5),
            scene_vec: mv(&pyr.scene_vec),
        }
    }

    #[test]
    fn omni_neck_conv2d_act_cat_parity_cpu_gpu_f16_amp() {
        let cfg = OmniModelConfig::new(
            OmniScale::TinyTest,
            [32, 32],
            3,
            2,
            WorldActionConfig::Discrete { num_actions: 4 },
        );
        let neck_cpu = OmniNeck::new(&cfg, &mut Rng::seed(1201)).unwrap();
        let mut rng = Rng::seed(1202);
        let pyr_cpu = make_pyr(2, &mut rng);
        let spec = OmniScale::TinyTest.spec();
        let w3 = Tensor::randn([2, spec.neck[0], 4, 4], 0.0, 0.3, &mut rng);
        let w4 = Tensor::randn([2, spec.neck[1], 2, 2], 0.0, 0.3, &mut rng);
        let w5 = Tensor::randn([2, spec.neck[2], 1, 1], 0.0, 0.3, &mut rng);

        // 1. CPU no_grad forward parity (full + pair_last with batch narrow slices).
        let (out_ev, ref_ev, pair_out) = {
            let _ng = no_grad();
            let o = neck_cpu.forward(&pyr_cpu).unwrap();
            let r = ref_neck_forward(&neck_cpu, &pyr_cpu);
            let p = neck_cpu.forward_pair_last_with_prev_n3(&pyr_cpu, 1).unwrap();
            (o, r, p)
        };
        assert_close(&out_ev.n3, &ref_ev.n3, 1e-5, 1e-5, "neck cpu no_grad n3");
        assert_close(&out_ev.n4, &ref_ev.n4, 1e-5, 1e-5, "neck cpu no_grad n4");
        assert_close(&out_ev.n5, &ref_ev.n5, 1e-5, 1e-5, "neck cpu no_grad n5");
        assert_close(&pair_out.0.n4, &ref_ev.n4.narrow(0, 1, 1).unwrap(), 1e-5, 1e-5, "neck pair n4");
        assert_close(&pair_out.0.n5, &ref_ev.n5.narrow(0, 1, 1).unwrap(), 1e-5, 1e-5, "neck pair n5");

        // 2. CPU autograd forward & backward parity (plus bit-exact grad vs no_grad parity).
        let p_tr = pyr_to(&pyr_cpu, Device::Cpu, DType::F32, true);
        let p_rf = pyr_to(&pyr_cpu, Device::Cpu, DType::F32, true);
        let o_tr = neck_cpu.forward(&p_tr).unwrap();
        let o_rf = ref_neck_forward(&neck_cpu, &p_rf);
        assert_bit_identical(&o_tr.n3, &out_ev.n3, "neck cpu grad vs no_grad n3");
        assert_bit_identical(&o_tr.n4, &out_ev.n4, "neck cpu grad vs no_grad n4");
        assert_bit_identical(&o_tr.n5, &out_ev.n5, "neck cpu grad vs no_grad n5");
        let loss_of = |o: &OmniNeckFeatures, w3: &Tensor, w4: &Tensor, w5: &Tensor| {
            o.n3.to_dtype(DType::F32)
                .unwrap()
                .mul(w3)
                .unwrap()
                .mean_all()
                .unwrap()
                .add(&o.n4.to_dtype(DType::F32).unwrap().mul(w4).unwrap().mean_all().unwrap())
                .unwrap()
                .add(&o.n5.to_dtype(DType::F32).unwrap().mul(w5).unwrap().mean_all().unwrap())
                .unwrap()
        };
        let g_tr = loss_of(&o_tr, &w3, &w4, &w5).backward().unwrap();
        let g_rf = loss_of(&o_rf, &w3, &w4, &w5).backward().unwrap();
        for (name, p) in neck_cpu.named_parameters() {
            assert_close(
                g_tr.get(&p).unwrap(),
                g_rf.get(&p).unwrap(),
                1e-5,
                1e-5,
                &format!("neck cpu grad {name}"),
            );
        }

        // 3. GPU F32, GPU F16, and GPU AMP parity.
        let Some(dev) = gpu() else { return };
        let mut neck_gpu = OmniNeck::new(&cfg, &mut Rng::seed(1201)).unwrap();
        neck_gpu.to_device(dev).unwrap();
        let p_g = pyr_to(&pyr_cpu, dev, DType::F32, false);
        let (w3_g, w4_g, w5_g) =
            (w3.to_device(dev).unwrap(), w4.to_device(dev).unwrap(), w5.to_device(dev).unwrap());
        let (o_ge, pair_g) = {
            let _ng = no_grad();
            (neck_gpu.forward(&p_g).unwrap(), neck_gpu.forward_pair_last_with_prev_n3(&p_g, 1).unwrap())
        };
        assert_close(&o_ge.n3, &ref_ev.n3, 3e-4, 3e-4, "neck gpu f32 no_grad n3");
        assert_close(&o_ge.n4, &ref_ev.n4, 3e-4, 3e-4, "neck gpu f32 no_grad n4");
        assert_close(&o_ge.n5, &ref_ev.n5, 3e-4, 3e-4, "neck gpu f32 no_grad n5");
        assert_close(&pair_g.0.n4, &ref_ev.n4.narrow(0, 1, 1).unwrap(), 3e-4, 3e-4, "neck gpu pair n4");

        let p_gt = pyr_to(&pyr_cpu, dev, DType::F32, true);
        let g_gt = loss_of(&neck_gpu.forward(&p_gt).unwrap(), &w3_g, &w4_g, &w5_g).backward().unwrap();
        for ((name, pc), (_, pg)) in neck_cpu.named_parameters().into_iter().zip(neck_gpu.named_parameters())
        {
            assert_close(
                g_gt.get(&pg).unwrap(),
                g_rf.get(&pc).unwrap(),
                8e-4,
                8e-4,
                &format!("neck gpu f32 grad {name}"),
            );
        }

        if folo_core::backend::computes_f16(dev) {
            let p_amp_ev = pyr_to(&pyr_cpu, dev, DType::F16, false);
            let o_amp_ev = {
                let _ng = no_grad();
                with_autocast(true, || neck_gpu.forward(&p_amp_ev).unwrap())
            };
            assert_eq!(
                (o_amp_ev.n3.dtype(), o_amp_ev.n4.dtype(), o_amp_ev.n5.dtype()),
                (DType::F16, DType::F16, DType::F16)
            );
            assert_close(&o_amp_ev.n3, &ref_ev.n3, 3e-2, 3e-2, "neck gpu amp no_grad n3");

            let p_amp = pyr_to(&pyr_cpu, dev, DType::F16, true);
            let o_amp = with_autocast(true, || neck_gpu.forward(&p_amp).unwrap());
            assert_eq!(
                (o_amp.n3.dtype(), o_amp.n4.dtype(), o_amp.n5.dtype()),
                (DType::F16, DType::F16, DType::F16)
            );
            let g_amp =
                loss_of(&o_amp, &w3_g, &w4_g, &w5_g).mul_scalar(65_536.0).unwrap().backward().unwrap();
            for (name, p) in neck_gpu.named_parameters() {
                let g = g_amp.get(&p).unwrap_or_else(|| panic!("neck amp missing grad {name}"));
                assert_eq!(g.dtype(), DType::F32, "neck amp grad dtype {name}");
                let vals = g.to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
                assert!(vals.iter().all(|v| v.is_finite()), "neck amp non-finite grad {name}");
            }

            let mut neck_f16 = OmniNeck::new(&cfg, &mut Rng::seed(1201)).unwrap();
            neck_f16.to_dtype(DType::F16).unwrap();
            neck_f16.to_device(dev).unwrap();
            let o_f16 = {
                let _ng = no_grad();
                neck_f16.forward(&p_amp_ev).unwrap()
            };
            assert_eq!(
                (o_f16.n3.dtype(), o_f16.n4.dtype(), o_f16.n5.dtype()),
                (DType::F16, DType::F16, DType::F16)
            );
            assert_close(&o_f16.n3, &ref_ev.n3, 3e-2, 3e-2, "neck gpu f16 eval n3");
            assert_close(&o_f16.n4, &ref_ev.n4, 3e-2, 3e-2, "neck gpu f16 eval n4");
            assert_close(&o_f16.n5, &ref_ev.n5, 3e-2, 3e-2, "neck gpu f16 eval n5");
        }
    }

    #[test]
    fn predictive_fusion_gate_conv_cat_and_amp_f16_grad_scaler() {
        let mut rng = Rng::seed(1301);
        let gate_cpu = PredictiveFusionGate::new([16, 24, 24], &mut rng).unwrap();
        {
            let _ng = no_grad();
            for g in [&gate_cpu.p3.gamma, &gate_cpu.p4.gamma, &gate_cpu.p5.gamma] {
                g.copy_from(&Tensor::randn(g.dims(), 0.0, 0.4, &mut rng)).unwrap();
            }
        }
        let n3 = Tensor::randn([2, 16, 8, 8], 0.0, 0.8, &mut rng);
        let n4 = Tensor::randn([2, 24, 4, 4], 0.0, 0.8, &mut rng);
        let n5 = Tensor::randn([2, 24, 2, 2], 0.0, 0.8, &mut rng);
        let f3 = Tensor::randn([2, 16, 8, 8], 0.0, 0.8, &mut rng);
        let f4 = Tensor::randn([2, 24, 4, 4], 0.0, 0.8, &mut rng);
        let f5 = Tensor::randn([2, 24, 2, 2], 0.0, 0.8, &mut rng);
        let w3 = Tensor::randn([2, 16, 8, 8], 0.0, 0.3, &mut rng);

        // 1. CPU no_grad & autograd bit-exact parity against explicit cat + sigmoid reference.
        let (ev_got, ev_ref) = {
            let _ng = no_grad();
            (gate_cpu.p3.forward(&n3, &f3).unwrap(), ref_fusion_level(&gate_cpu.p3, &n3, &f3))
        };
        assert_bit_identical(&ev_got, &ev_ref, "fusion cpu no_grad p3");

        let (n3_t, f3_t) = (n3.detach().requires_grad_(), f3.detach().requires_grad_());
        let (n3_r, f3_r) = (n3.detach().requires_grad_(), f3.detach().requires_grad_());
        let y_t = gate_cpu.p3.forward(&n3_t, &f3_t).unwrap();
        let y_r = ref_fusion_level(&gate_cpu.p3, &n3_r, &f3_r);
        assert_bit_identical(&y_t, &ev_got, "fusion cpu grad vs no_grad p3");
        assert_bit_identical(&y_t, &y_r, "fusion cpu train p3");
        let g_t = y_t.mul(&w3).unwrap().mean_all().unwrap().backward().unwrap();
        let g_r = y_r.mul(&w3).unwrap().mean_all().unwrap().backward().unwrap();
        assert_close(g_t.get(&n3_t).unwrap(), g_r.get(&n3_r).unwrap(), 1e-5, 1e-5, "fusion cpu dn3");
        assert_close(g_t.get(&f3_t).unwrap(), g_r.get(&f3_r).unwrap(), 1e-5, 1e-5, "fusion cpu df3");
        for (name, p) in gate_cpu.p3.named_parameters() {
            assert_close(
                g_t.get(&p).unwrap(),
                g_r.get(&p).unwrap(),
                1e-5,
                1e-5,
                &format!("fusion cpu grad {name}"),
            );
        }

        // 2. GPU F32, F16, AMP F16 output + GradScaler(65536.0) safety + ForwardPlans replay.
        let Some(dev) = gpu() else { return };
        let mut gate_gpu = PredictiveFusionGate::new([16, 24, 24], &mut Rng::seed(1301)).unwrap();
        {
            let _ng = no_grad();
            for ((_, pc), (_, pg)) in gate_cpu.named_parameters().into_iter().zip(gate_gpu.named_parameters())
            {
                pg.copy_from(&pc).unwrap();
            }
        }
        gate_gpu.to_device(dev).unwrap();

        let (n3_g, f3_g, w3_g) =
            (n3.to_device(dev).unwrap(), f3.to_device(dev).unwrap(), w3.to_device(dev).unwrap());
        let y_ge = {
            let _ng = no_grad();
            gate_gpu.p3.forward(&n3_g, &f3_g).unwrap()
        };
        assert_close(&y_ge, &ev_ref, 2e-4, 2e-4, "fusion gpu f32 no_grad");

        let (n3_gt, f3_gt) = (n3_g.detach().requires_grad_(), f3_g.detach().requires_grad_());
        let g_gt = gate_gpu
            .p3
            .forward(&n3_gt, &f3_gt)
            .unwrap()
            .mul(&w3_g)
            .unwrap()
            .mean_all()
            .unwrap()
            .backward()
            .unwrap();
        assert_close(g_gt.get(&n3_gt).unwrap(), g_r.get(&n3_r).unwrap(), 5e-4, 5e-4, "fusion gpu f32 dn3");
        assert_close(
            g_gt.get(&gate_gpu.p3.gamma).unwrap(),
            g_r.get(&gate_cpu.p3.gamma).unwrap(),
            5e-4,
            5e-4,
            "fusion gpu f32 dgamma",
        );

        if folo_core::backend::computes_f16(dev) {
            // Pure F16 inference.
            let mut gate_f16 = PredictiveFusionGate::new([16, 24, 24], &mut Rng::seed(1301)).unwrap();
            {
                let _ng = no_grad();
                for ((_, pc), (_, pf)) in
                    gate_cpu.named_parameters().into_iter().zip(gate_f16.named_parameters())
                {
                    pf.copy_from(&pc).unwrap();
                }
            }
            gate_f16.to_dtype(DType::F16).unwrap();
            gate_f16.to_device(dev).unwrap();
            let y_f16 = {
                let _ng = no_grad();
                gate_f16
                    .p3
                    .forward(&n3_g.to_dtype(DType::F16).unwrap(), &f3_g.to_dtype(DType::F16).unwrap())
                    .unwrap()
            };
            assert_eq!(y_f16.dtype(), DType::F16);
            assert_close(&y_f16, &ev_ref, 2e-2, 2e-2, "fusion gpu f16 no_grad");

            // GPU AMP training: PredictiveFusionLevel MUST return F16 while keeping gamma grads F32 & finite
            // under GradScaler(65536.0) even on a large spatial map (2 * 32 * 32 = 2048 elements/ch).
            let big_n3 = Tensor::randn([2, 16, 32, 32], 0.0, 1.0, &mut rng)
                .to_device(dev)
                .unwrap()
                .to_dtype(DType::F16)
                .unwrap()
                .requires_grad_();
            let big_f3 = Tensor::randn([2, 16, 32, 32], 0.0, 1.0, &mut rng)
                .to_device(dev)
                .unwrap()
                .to_dtype(DType::F16)
                .unwrap()
                .requires_grad_();
            let neck_amp = OmniNeckFeatures {
                n3: big_n3,
                n4: n4.to_device(dev).unwrap().to_dtype(DType::F16).unwrap().requires_grad_(),
                n5: n5.to_device(dev).unwrap().to_dtype(DType::F16).unwrap().requires_grad_(),
            };
            let prior_amp = FuturePyramid {
                f3: big_f3,
                f4: f4.to_device(dev).unwrap().to_dtype(DType::F16).unwrap().requires_grad_(),
                f5: f5.to_device(dev).unwrap().to_dtype(DType::F16).unwrap().requires_grad_(),
            };
            let fused_amp = with_autocast(true, || gate_gpu.forward(&neck_amp, &prior_amp).unwrap());
            assert_eq!(fused_amp.n3.dtype(), DType::F16, "AMP fused n3 must stay F16 for OmniDetectHead");
            assert_eq!(fused_amp.n4.dtype(), DType::F16, "AMP fused n4 must stay F16 for OmniDetectHead");
            assert_eq!(fused_amp.n5.dtype(), DType::F16, "AMP fused n5 must stay F16 for OmniDetectHead");

            // Mean loss scaled by GradScaler(65536.0): per-element grad stays finite in F16 while
            // sum_to([1, C, 1, 1]) over 2048 elements stays strictly F32 and overflow-free.
            let amp_loss = fused_amp
                .n3
                .to_dtype(DType::F32)
                .unwrap()
                .square()
                .unwrap()
                .mean_all()
                .unwrap()
                .add(&fused_amp.n4.to_dtype(DType::F32).unwrap().square().unwrap().mean_all().unwrap())
                .unwrap()
                .add(&fused_amp.n5.to_dtype(DType::F32).unwrap().square().unwrap().mean_all().unwrap())
                .unwrap()
                .mul_scalar(65_536.0)
                .unwrap();
            let grads_amp = amp_loss.backward().unwrap();
            for (lbl, p) in
                [("p3", &gate_gpu.p3.gamma), ("p4", &gate_gpu.p4.gamma), ("p5", &gate_gpu.p5.gamma)]
            {
                let g = grads_amp.get(p).unwrap_or_else(|| panic!("missing AMP {lbl}.gamma grad"));
                assert_eq!(g.dtype(), DType::F32, "{lbl}.gamma grad must stay F32");
                let vals = g.to_device(Device::Cpu).unwrap().to_vec::<f32>().unwrap();
                assert!(
                    vals.iter().all(|v| v.is_finite()),
                    "{lbl}.gamma grad overflowed under GradScaler(65536)"
                );
                assert!(vals.iter().any(|v| v.abs() > 0.0), "{lbl}.gamma grad must be non-zero");
            }

            // End-to-end FoloOmniModel::forward_vision_with_prior under GPU AMP keeps OmniDetectHead in F16.
            let cfg = OmniModelConfig::new(
                OmniScale::TinyTest,
                [32, 32],
                3,
                2,
                WorldActionConfig::Discrete { num_actions: 4 },
            );
            let mut omni = FoloOmniModel::new(cfg, &mut Rng::seed(1309)).unwrap();
            omni.to_device(dev).unwrap();
            let spec = OmniScale::TinyTest.spec();
            let x_in = Tensor::randn([2, 3, 32, 32], 0.0, 0.5, &mut rng).to_device(dev).unwrap();
            let prior_in = FuturePyramid {
                f3: Tensor::randn([2, spec.neck[0], 4, 4], 0.0, 0.5, &mut rng)
                    .to_device(dev)
                    .unwrap()
                    .to_dtype(DType::F16)
                    .unwrap(),
                f4: Tensor::randn([2, spec.neck[1], 2, 2], 0.0, 0.5, &mut rng)
                    .to_device(dev)
                    .unwrap()
                    .to_dtype(DType::F16)
                    .unwrap(),
                f5: Tensor::randn([2, spec.neck[2], 1, 1], 0.0, 0.5, &mut rng)
                    .to_device(dev)
                    .unwrap()
                    .to_dtype(DType::F16)
                    .unwrap(),
            };
            let (head, fused_neck, _) =
                with_autocast(true, || omni.forward_vision_with_prior(&x_in, &prior_in).unwrap());
            assert_eq!(fused_neck.n3.dtype(), DType::F16);
            assert_eq!(head.box_raw.dtype(), DType::F16, "OmniDetectHead box_raw must run in F16 under AMP");
            assert_eq!(head.cls_raw.dtype(), DType::F16, "OmniDetectHead cls_raw must run in F16 under AMP");

            // Verify ForwardPlans replay in detect_image stays 100% intact with conv2d_act_cat active.
            omni.eval();
            let img = Image { width: 32, height: 32, data: vec![128u8; 32 * 32 * 3] };
            let nms = NmsConfig::default();
            for _ in 0..5 {
                let _ = omni.detect_image(&img, &nms, 0.25).unwrap();
            }
            assert!(
                omni.vision_plan_replays() >= 3,
                "expected ForwardPlans replays >= 3 in detect_image (replays={}, refusal={:?})",
                omni.vision_plan_replays(),
                omni.vision_plan_refusal()
            );
            assert!(omni.vision_plan_refusal().is_none());
        }
    }
}

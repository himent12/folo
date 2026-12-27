//! GroupNorm + SiLU SPD-PAN neck ([`OmniNeck`]) and zero-init content-adaptive
//! World → Vision [`PredictiveFusionGate`].

use folo_core::rng::Rng;
use folo_core::{DType, NormAct, Tensor, UnaryOp, is_grad_enabled};
use folo_nn::{Conv2d, Conv2dConfig, Forward, Module, TensorKind, init};
use folo_vision::model::v2::space_to_depth_2x2;

use super::bridge::FuturePyramid;
use super::encoder::{NeckInputs, PerceptionPyramid};
use super::fused_gpu::group_norm_film_act_infer;
use super::ops::{ConvGnSilu, GnResBlock, match_dtype, match_dtype_into, upsample_to};
use crate::config::OmniModelConfig;
use crate::error::{OmniError, Result, ensure_omni};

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
pub(super) fn conv_gn_silu_cat(layer: &ConvGnSilu, xs: &[&Tensor]) -> Result<Tensor> {
    if xs.first().is_some_and(|x| x.device().is_gpu()) {
        let p = layer.conv.config().params();
        let h = Tensor::conv2d_act_cat(xs, &layer.conv.weight, layer.conv.bias.as_ref(), &p, None)?;
        group_norm_film_act_infer(&layer.norm, &h, None, None, NormAct::Silu)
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

    let up_proj = {
        let lo_proj = lo.conv2d_with(&w_lo, None, &p)?;
        upsample_to(&lo_proj, target_hw)?
    };

    let hi_proj = {
        let hi_dt = up_proj.dtype();
        let hi_cast: Vec<Tensor> = hi.iter().map(|h| match_dtype(h, hi_dt)).collect::<Result<_>>()?;
        let hi_refs: Vec<&Tensor> = hi_cast.iter().collect();
        let proj = conv_linear_cat(&hi_refs, &w_hi, b_src.as_ref(), &p)?;
        match_dtype_into(proj, up_proj.dtype())?
    };
    let summed = up_proj.add(&hi_proj)?;
    drop((up_proj, hi_proj));
    group_norm_film_act_infer(&layer.norm, &summed, None, None, NormAct::Silu)
}

/// Multi-scale detection features emitted by [`OmniNeck`] (or fused by [`PredictiveFusionGate`]).
#[derive(Debug, Clone)]
pub struct OmniNeckFeatures {
    /// Optional stride-4 high-resolution detection features `[B, enc_c2, H/4, W/4]` when `p2_head = true`.
    pub n2: Option<Tensor>,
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
    /// Optional top-down stride-4 P2 fusion projection `cat[up(n3), s2] -> c2` when `p2_head = true`.
    pub out2_proj: Option<ConvGnSilu>,
    /// Optional stride-4 P2 refinement residual block (`c2 -> c2`) when `p2_head = true`.
    pub out2_res: Option<GnResBlock>,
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

        let (out2_proj, out2_res) = if config.p2_head {
            let proj = ConvGnSilu::new(nc3 + c2, c2, 1, 1, 0, groups, rng)?;
            let res = GnResBlock::new(c2, c2, groups, rng)?;
            (Some(proj), Some(res))
        } else {
            (None, None)
        };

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
            out2_proj,
            out2_res,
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
            group_norm_film_act_infer(&self.p2_proj.norm, &h, None, None, NormAct::Silu)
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

        let td4 = self.td4_res.forward_owned(conv_gn_silu_up_split(&self.td4_proj, p5, &[p4], [h4, w4])?)?;
        let out3_in = {
            let p2_spd = self.forward_p2_proj(s2)?;
            conv_gn_silu_up_split(&self.out3_proj, &td4, &[p3, &p2_spd], [h3, w3])?
        };
        let n3 = self.out3_res.forward_owned(out3_in)?;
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
        let n4 = {
            let fused4 = {
                let d3 = self.down3.forward(n3)?;
                let td4_c = match_dtype(td4, d3.dtype())?;
                conv_gn_silu_cat(&self.out4_proj, &[&d3, &td4_c])?
            };
            self.out4_res.forward_owned(fused4)?
        };
        let n5 = {
            let fused5 = {
                let d4 = self.down4.forward(&n4)?;
                let p5_c = match_dtype(p5, d4.dtype())?;
                conv_gn_silu_cat(&self.out5_proj, &[&d4, &p5_c])?
            };
            self.out5_res.forward_owned(fused5)?
        };
        Ok((n4, n5))
    }

    /// Compute optional stride-4 P2 neck features `out2_res(conv_gn_silu_up_split(out2_proj, n3, &[s2], [h2, w2]))`.
    fn forward_p2(&self, s2: &Tensor, n3: &Tensor) -> Result<Option<Tensor>> {
        let (Some(out2_proj), Some(out2_res)) = (&self.out2_proj, &self.out2_res) else {
            return Ok(None);
        };
        let (_, _, h2, w2) = s2.dims4()?;
        let fused = conv_gn_silu_up_split(out2_proj, n3, &[s2], [h2, w2])?;
        Ok(Some(out2_res.forward_owned(fused)?))
    }

    /// Run bottom-up stage consuming `td4` and `p5` so each drops immediately after its projection.
    fn forward_bottom_up_owned(&self, n3: &Tensor, td4: Tensor, p5: Tensor) -> Result<(Tensor, Tensor)> {
        let n4 = {
            let fused4 = {
                let d3 = self.down3.forward(n3)?;
                let td4_c = match_dtype_into(td4, d3.dtype())?;
                conv_gn_silu_cat(&self.out4_proj, &[&d3, &td4_c])?
            };
            self.out4_res.forward_owned(fused4)?
        };
        let n5 = {
            let fused5 = {
                let d4 = self.down4.forward(&n4)?;
                let p5_c = match_dtype_into(p5, d4.dtype())?;
                conv_gn_silu_cat(&self.out5_proj, &[&d4, &p5_c])?
            };
            self.out5_res.forward_owned(fused5)?
        };
        Ok((n4, n5))
    }

    /// Consuming neck pass releasing each encoder pyramid level (`p4`, `s2`, `p3`, `td4`, `p5`)
    /// immediately after its last consumer.
    pub(crate) fn forward_into_inputs_opt(
        &self,
        pyr: NeckInputs,
        compute_p2: bool,
    ) -> Result<(OmniNeckFeatures, Tensor)> {
        let NeckInputs { s2, p3, p4, p5, scene_vec } = pyr;
        let (_, _, h4, w4) = p4.dims4()?;
        let (_, _, h3, w3) = p3.dims4()?;
        let need_p2 = compute_p2 && self.out2_proj.is_some();

        let td4 = {
            let fused4 = conv_gn_silu_up_split(&self.td4_proj, &p5, &[&p4], [h4, w4])?;
            drop(p4);
            self.td4_res.forward_owned(fused4)?
        };
        let (n3, s2_opt) = {
            let p2_spd = self.forward_p2_proj(&s2)?;
            // `s2` is dead once `p2_proj` finishes whenever the stride-4 head is inactive.
            let s2_opt = need_p2.then_some(s2);
            let out3_in = conv_gn_silu_up_split(&self.out3_proj, &td4, &[&p3, &p2_spd], [h3, w3])?;
            drop((p2_spd, p3));
            (self.out3_res.forward_owned(out3_in)?, s2_opt)
        };
        let n2 = match s2_opt {
            Some(s2) => self.forward_p2(&s2, &n3)?,
            None => None,
        };
        let (n4, n5) = self.forward_bottom_up_owned(&n3, td4, p5)?;
        Ok((OmniNeckFeatures { n2, n3, n4, n5 }, scene_vec))
    }

    /// Consuming top-down-only pass emitting `n3` and releasing `(p4, p5, s2, p3, td4)` immediately.
    pub(crate) fn forward_into_n3_only(&self, pyr: NeckInputs) -> Result<Tensor> {
        let NeckInputs { s2, p3, p4, p5, scene_vec } = pyr;
        drop(scene_vec);
        let (_, _, h4, w4) = p4.dims4()?;
        let (_, _, h3, w3) = p3.dims4()?;
        let td4 = {
            let fused4 = conv_gn_silu_up_split(&self.td4_proj, &p5, &[&p4], [h4, w4])?;
            drop((p4, p5));
            self.td4_res.forward_owned(fused4)?
        };
        let out3_in = {
            let p2_spd = self.forward_p2_proj(&s2)?;
            drop(s2);
            let y = conv_gn_silu_up_split(&self.out3_proj, &td4, &[&p3, &p2_spd], [h3, w3])?;
            drop((p3, td4));
            y
        };
        self.out3_res.forward_owned(out3_in)
    }

    /// Consuming pair pass (`[prev; last]`) releasing each encoder pyramid level immediately after
    /// its last consumer and returning `(neck_last, n3_prev, scene_vec_last)`.
    pub(crate) fn forward_pair_into_inputs_last_with_prev_n3_opt(
        &self,
        pyr_pair: NeckInputs,
        batch: usize,
        compute_p2: bool,
    ) -> Result<(OmniNeckFeatures, Tensor, Tensor)> {
        let NeckInputs { s2, p3, p4, p5, scene_vec } = pyr_pair;
        let (_, _, h4, w4) = p4.dims4()?;
        let (_, _, h3, w3) = p3.dims4()?;
        let need_p2 = compute_p2 && self.out2_proj.is_some();

        let td4_pair = {
            let fused4 = conv_gn_silu_up_split(&self.td4_proj, &p5, &[&p4], [h4, w4])?;
            drop(p4);
            self.td4_res.forward_owned(fused4)?
        };
        let s2_last = need_p2.then(|| s2.narrow(0, batch, batch)).transpose()?;
        let n3_pair = {
            let out3_in = {
                let p2_spd = self.forward_p2_proj(&s2)?;
                drop(s2);
                let y = conv_gn_silu_up_split(&self.out3_proj, &td4_pair, &[&p3, &p2_spd], [h3, w3])?;
                drop(p3);
                y
            };
            self.out3_res.forward_owned(out3_in)?
        };
        let n3_prev = n3_pair.narrow(0, 0, batch)?;
        let n3_last = n3_pair.narrow(0, batch, batch)?;
        drop(n3_pair);
        let n2_last = match s2_last {
            Some(s2_l) => self.forward_p2(&s2_l, &n3_last)?,
            None => None,
        };
        let td4_last = td4_pair.narrow(0, batch, batch)?;
        drop(td4_pair);
        let p5_last = p5.narrow(0, batch, batch)?;
        drop(p5);
        let (n4_last, n5_last) = self.forward_bottom_up_owned(&n3_last, td4_last, p5_last)?;
        let scene_vec_last = scene_vec.narrow(0, batch, batch)?;
        Ok((OmniNeckFeatures { n2: n2_last, n3: n3_last, n4: n4_last, n5: n5_last }, n3_prev, scene_vec_last))
    }

    fn forward_levels_opt(
        &self,
        s2: &Tensor,
        p3: &Tensor,
        p4: &Tensor,
        p5: &Tensor,
        compute_p2: bool,
    ) -> Result<OmniNeckFeatures> {
        let (n3, td4) = self.forward_top_down_levels(s2, p3, p4, p5)?;
        let n2 = if compute_p2 { self.forward_p2(s2, &n3)? } else { None };
        let (n4, n5) = self.forward_bottom_up(&n3, &td4, p5)?;
        Ok(OmniNeckFeatures { n2, n3, n4, n5 })
    }

    fn forward_levels(&self, s2: &Tensor, p3: &Tensor, p4: &Tensor, p5: &Tensor) -> Result<OmniNeckFeatures> {
        self.forward_levels_opt(s2, p3, p4, p5, true)
    }

    /// Fuse [`PerceptionPyramid`] `(s2, p3, p4, p5)` into [`OmniNeckFeatures`] `{ n2?, n3, n4, n5 }`.
    pub fn forward(&self, pyr: &PerceptionPyramid) -> Result<OmniNeckFeatures> {
        self.forward_levels(&pyr.s2, &pyr.p3, &pyr.p4, &pyr.p5)
    }

    /// Fuse compact [`NeckInputs`] `(s2, p3, p4, p5)` into [`OmniNeckFeatures`] `{ n2?, n3, n4, n5 }`.
    pub(crate) fn forward_from_inputs(&self, pyr: &NeckInputs) -> Result<OmniNeckFeatures> {
        self.forward_levels(&pyr.s2, &pyr.p3, &pyr.p4, &pyr.p5)
    }

    /// Fuse compact [`NeckInputs`] with explicit control over whether optional stride-4 `n2` is computed.
    pub(crate) fn forward_from_inputs_opt(
        &self,
        pyr: &NeckInputs,
        compute_p2: bool,
    ) -> Result<OmniNeckFeatures> {
        self.forward_levels_opt(&pyr.s2, &pyr.p3, &pyr.p4, &pyr.p5, compute_p2)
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

    #[allow(clippy::too_many_arguments)]
    fn forward_pair_levels_last_with_prev_n3_opt(
        &self,
        s2: &Tensor,
        p3: &Tensor,
        p4: &Tensor,
        p5: &Tensor,
        prev_len: usize,
        batch: usize,
        compute_p2: bool,
    ) -> Result<(OmniNeckFeatures, Tensor)> {
        let (n3_pair, td4_pair) = self.forward_top_down_levels(s2, p3, p4, p5)?;
        let n3_prev = n3_pair.narrow(0, 0, prev_len)?;
        let n3_last = n3_pair.narrow(0, prev_len, batch)?;
        let td4_last = td4_pair.narrow(0, prev_len, batch)?;
        let p5_last = p5.narrow(0, prev_len, batch)?;
        let n2_last = if compute_p2 && self.out2_proj.is_some() {
            let s2_last = s2.narrow(0, prev_len, batch)?;
            self.forward_p2(&s2_last, &n3_last)?
        } else {
            None
        };
        let (n4_last, n5_last) = self.forward_bottom_up(&n3_last, &td4_last, &p5_last)?;
        Ok((OmniNeckFeatures { n2: n2_last, n3: n3_last, n4: n4_last, n5: n5_last }, n3_prev))
    }

    pub(crate) fn forward_pair_offset_last_with_prev_n3_opt(
        &self,
        pyr_pair: &PerceptionPyramid,
        prev_len: usize,
        batch: usize,
        compute_p2: bool,
    ) -> Result<(OmniNeckFeatures, Tensor)> {
        self.forward_pair_levels_last_with_prev_n3_opt(
            &pyr_pair.s2,
            &pyr_pair.p3,
            &pyr_pair.p4,
            &pyr_pair.p5,
            prev_len,
            batch,
            compute_p2,
        )
    }

    pub(crate) fn forward_pair_last_with_prev_n3_opt(
        &self,
        pyr_pair: &PerceptionPyramid,
        batch: usize,
        compute_p2: bool,
    ) -> Result<(OmniNeckFeatures, Tensor)> {
        self.forward_pair_offset_last_with_prev_n3_opt(pyr_pair, batch, batch, compute_p2)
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
        if let Some(ref proj) = self.out2_proj {
            f("out2_proj", proj);
        }
        if let Some(ref res) = self.out2_res {
            f("out2_res", res);
        }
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

struct PreparedFusionLevel {
    diff: Tensor,
    gate: Tensor,
    diff_l1: Tensor,
    obs_l1: Tensor,
    gate_mean: Tensor,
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

    fn compute_diff_and_gate(&self, n: &Tensor, f: &Tensor) -> Result<(Tensor, Tensor)> {
        let (bn, cn, hn, wn) = n.dims4().map_err(|_| {
            OmniError::Invalid(format!("PredictiveFusionLevel: expected NCHW neck feat, got {:?}", n.dims()))
        })?;
        let (bf, cf, hf, wf) = f.dims4().map_err(|_| {
            OmniError::Invalid(format!(
                "PredictiveFusionLevel: expected NCHW future feat, got {:?}",
                f.dims()
            ))
        })?;
        ensure_omni!(
            cn == self.channels && (bn, cn, hn, wn) == (bf, cf, hf, wf),
            "PredictiveFusionLevel: neck {:?} and future {:?} must both have {} channels and identical shapes",
            n.dims(),
            f.dims(),
            self.channels
        );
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
            let logits = {
                let joined = Tensor::cat(&[n, &f_c, &abs_diff], 1)?;
                self.gate_conv.forward(&joined)?
            };
            logits.sigmoid()?
        };
        drop((f_c, abs_diff));
        Ok((diff, gate))
    }

    fn blend_core(
        &self,
        n: &Tensor,
        diff: &Tensor,
        gate: &Tensor,
        scale_scalar: Option<f32>,
        scale_tensor: Option<&Tensor>,
    ) -> Result<Tensor> {
        if let Some(s) = scale_scalar {
            ensure_omni!(
                s.is_finite() && s >= 0.0,
                "PredictiveFusionLevel: reliability_scale must be finite and >= 0.0, got {s}"
            );
            if s == 0.0 {
                return Ok(n.clone());
            }
        }
        // Keep `n + gamma * gate * diff` in F32 under AMP autocast (or mixed dtype) so
        // `sum_to([1, C, 1, 1])` gradients on `gamma` never overflow `F16` under
        // `GradScaler(65536.0)`, then cast the fused feature map back to `dt` (`F16` under AMP)
        // so downstream `OmniDetectHead` stays in `F16` instead of running in `F32`.
        let dt = gate.dtype();
        let upcast = (folo_core::autocast_dtype().is_some() && is_grad_enabled()) || self.gamma.dtype() != dt;
        let target_dt = if upcast { DType::F32 } else { dt };

        let n_c = match_dtype(n, target_dt)?;
        let delta = {
            let gate_c = match_dtype(gate, target_dt)?;
            let diff_c = match_dtype(diff, target_dt)?;
            let mut gamma_c = match_dtype(&self.gamma, target_dt)?;
            if let Some(s) = scale_scalar
                && s != 1.0
            {
                gamma_c = gamma_c.mul_scalar(s)?;
            }
            if let Some(st) = scale_tensor {
                gamma_c = gamma_c.mul(&match_dtype(st, target_dt)?)?;
            }
            let scaled = gamma_c.mul(&gate_c)?;
            drop((gamma_c, gate_c));
            scaled.mul(&diff_c)?
        };
        let mut out = n_c.add(&delta)?;
        drop(delta);
        if let Some(st) = scale_tensor {
            // Device-side select guarantees exact raw neck `n_c` when `st == 0.0`, preventing
            // `0.0 * Inf = NaN` from poisoning abstained GPU planned outputs on overflow/NaN priors.
            out = st.gt_scalar(0.0)?.where_cond(&out, &n_c)?;
        }
        drop(n_c);
        match_dtype_into(out, dt)
    }

    /// Blend current neck feature `n` with world-predicted prior `f` (identical `[B, C, H, W]` shapes).
    pub fn forward(&self, n: &Tensor, f: &Tensor) -> Result<Tensor> {
        let (diff, gate) = self.compute_diff_and_gate(n, f)?;
        self.blend_core(n, &diff, &gate, None, None)
    }

    fn prepare_telemetry(&self, n: &Tensor, f: &Tensor) -> Result<PreparedFusionLevel> {
        let (diff, gate) = self.compute_diff_and_gate(n, f)?;
        // Compute telemetry differences in strict F32 so extreme finite F16 features
        // (e.g. `40000 - (-40000)`) cannot overflow to Inf before reduction.
        let n_f32 = match_dtype(n, DType::F32)?;
        let f_f32 = match_dtype(f, DType::F32)?;
        let diff_l1 = f_f32.sub(&n_f32)?.abs()?.mean_all()?.reshape([1, 1])?;
        let obs_l1 = n_f32.abs()?.mean_all()?.reshape([1, 1])?;
        let gate_mean = match_dtype(&gate, DType::F32)?.mean_all()?.reshape([1, 1])?;
        Ok(PreparedFusionLevel { diff, gate, diff_l1, obs_l1, gate_mean })
    }

    fn blend_prepared(
        &self,
        n: &Tensor,
        prep: &PreparedFusionLevel,
        scale_scalar: Option<f32>,
        scale_tensor: Option<&Tensor>,
    ) -> Result<Tensor> {
        self.blend_core(n, &prep.diff, &prep.gate, scale_scalar, scale_tensor)
    }

    /// Blend current neck feature `n` with world-predicted prior `f` while emitting device-resident
    /// `F32` `[1, 3]` telemetry `[mean(|f - n|), mean(|n|), mean(gate)]`.
    ///
    /// When `reliability_scale` is `None` or `Some(1.0)`, the fused output is bit-identical to
    /// [`Self::forward`]; when `Some(0.0)`, returns `n` directly.
    pub fn forward_with_telemetry(
        &self,
        n: &Tensor,
        f: &Tensor,
        reliability_scale: Option<f32>,
    ) -> Result<(Tensor, Tensor)> {
        let prep = self.prepare_telemetry(n, f)?;
        let fused = self.blend_prepared(n, &prep, reliability_scale, None)?;
        let telemetry = Tensor::cat(&[prep.diff_l1, prep.obs_l1, prep.gate_mean], 1)?;
        Ok((fused, telemetry))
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
            n2: neck.n2.clone(),
            n3: self.p3.forward(&neck.n3, &prior.f3)?,
            n4: self.p4.forward(&neck.n4, &prior.f4)?,
            n5: self.p5.forward(&neck.n5, &prior.f5)?,
        })
    }

    fn forward_telemetry_inner(
        &self,
        neck: &OmniNeckFeatures,
        prior: &FuturePyramid,
        reliability_scale: Option<f32>,
        reliability_params: Option<&Tensor>,
    ) -> Result<(OmniNeckFeatures, Tensor)> {
        let p3 = self.p3.prepare_telemetry(&neck.n3, &prior.f3)?;
        let p4 = self.p4.prepare_telemetry(&neck.n4, &prior.f4)?;
        let p5 = self.p5.prepare_telemetry(&neck.n5, &prior.f5)?;
        let scale_t = reliability_params
            .map(|rp| {
                crate::uncertainty::surprise::compute_device_reliability_scale(
                    [&p3.diff_l1, &p4.diff_l1, &p5.diff_l1],
                    [&p3.obs_l1, &p4.obs_l1, &p5.obs_l1],
                    rp,
                )
            })
            .transpose()?;
        let fused = OmniNeckFeatures {
            n2: neck.n2.clone(),
            n3: self.p3.blend_prepared(&neck.n3, &p3, reliability_scale, scale_t.as_ref())?,
            n4: self.p4.blend_prepared(&neck.n4, &p4, reliability_scale, scale_t.as_ref())?,
            n5: self.p5.blend_prepared(&neck.n5, &p5, reliability_scale, scale_t.as_ref())?,
        };
        let mut parts = vec![
            p3.diff_l1,
            p4.diff_l1,
            p5.diff_l1,
            p3.obs_l1,
            p4.obs_l1,
            p5.obs_l1,
            p3.gate_mean,
            p4.gate_mean,
            p5.gate_mean,
        ];
        if let Some(st) = scale_t {
            parts.push(st.reshape([1, 1])?);
        }
        Ok((fused, Tensor::cat(&parts, 1)?))
    }

    /// Fuse current [`OmniNeckFeatures`] with a world-predicted [`FuturePyramid`] while emitting a
    /// device-resident `F32` `[1, 9]` telemetry summary tensor:
    /// `[diff_l1_p3, diff_l1_p4, diff_l1_p5, obs_l1_p3, obs_l1_p4, obs_l1_p5, gate_p3, gate_p4, gate_p5]`.
    ///
    /// When `reliability_scale` is `None` or `Some(1.0)`, the fused features are bit-identical to
    /// [`Self::forward`]; when `Some(0.0)`, returns `neck` directly.
    pub fn forward_with_telemetry(
        &self,
        neck: &OmniNeckFeatures,
        prior: &FuturePyramid,
        reliability_scale: Option<f32>,
    ) -> Result<(OmniNeckFeatures, Tensor)> {
        self.forward_telemetry_inner(neck, prior, reliability_scale, None)
    }

    /// Fuse current [`OmniNeckFeatures`] with `prior` using zero-sync on-device reliability gating
    /// computed from `reliability_params` (`[8]` `F32` device tensor), returning
    /// `(fused, telemetry [1, 10])` where the 10th element carries the applied device scale.
    pub(crate) fn forward_gated_with_telemetry(
        &self,
        neck: &OmniNeckFeatures,
        prior: &FuturePyramid,
        reliability_params: &Tensor,
    ) -> Result<(OmniNeckFeatures, Tensor)> {
        self.forward_telemetry_inner(neck, prior, None, Some(reliability_params))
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
    use folo_core::{DType, Tensor, no_grad, with_autocast};
    use folo_nn::Module;

    use super::{OmniNeck, OmniNeckFeatures, PredictiveFusionGate};
    use crate::config::OmniScale;
    use crate::model::bridge::FuturePyramid;
    use crate::model::encoder::PerceptionPyramid;
    use crate::test_util::{assert_close, gpu, tiny_disc_cfg, to_cpu_f32};

    #[test]
    fn neck_pair_split_and_predictive_gate_amp_grad_scaler() {
        let neck = OmniNeck::new(&tiny_disc_cfg(3), &mut Rng::seed(1201)).unwrap();
        let [c0, c1, c2, c3, c4, c5] = OmniScale::TinyTest.spec().encoder;
        let mut rng = Rng::seed(1202);
        let pyr = PerceptionPyramid {
            s0: Tensor::zeros([2, c0, 32, 32]),
            s1: Tensor::zeros([2, c1, 16, 16]),
            s2: Tensor::randn([2, c2, 8, 8], 0.0, 0.5, &mut rng),
            p3: Tensor::randn([2, c3, 4, 4], 0.0, 0.5, &mut rng),
            p4: Tensor::randn([2, c4, 2, 2], 0.0, 0.5, &mut rng),
            p5: Tensor::randn([2, c5, 1, 1], 0.0, 0.5, &mut rng),
            scene_vec: Tensor::zeros([2, 2 * c5]),
        };
        let (full, pair) = {
            let _ng = no_grad();
            (neck.forward(&pyr).unwrap(), neck.forward_pair_last_with_prev_n3_opt(&pyr, 1, true).unwrap())
        };
        assert_close(&pair.0.n4, &full.n4.narrow(0, 1, 1).unwrap(), 1e-5, 1e-5, "pair n4");
        assert_close(&pair.0.n5, &full.n5.narrow(0, 1, 1).unwrap(), 1e-5, 1e-5, "pair n5");
        assert!(pair.0.n2.is_none());

        let p2_neck = OmniNeck::new(&tiny_disc_cfg(3).with_p2_head(true), &mut Rng::seed(1302)).unwrap();
        p2_neck.eval();
        let (pair_p2, pair_skip, full_p2) = {
            let _ng = no_grad();
            (
                p2_neck.forward_pair_last_with_prev_n3_opt(&pyr, 1, true).unwrap(),
                p2_neck.forward_pair_last_with_prev_n3_opt(&pyr, 1, false).unwrap(),
                p2_neck.forward(&pyr).unwrap(),
            )
        };
        assert!(pair_skip.0.n2.is_none());
        assert_close(&pair_p2.1, &full_p2.n3.narrow(0, 0, 1).unwrap(), 1e-5, 1e-5, "p2 pair prev_n3");
        assert_close(
            pair_p2.0.n2.as_ref().unwrap(),
            &full_p2.n2.as_ref().unwrap().narrow(0, 1, 1).unwrap(),
            1e-5,
            1e-5,
            "p2 pair n2",
        );
        assert_close(&pair_p2.0.n3, &full_p2.n3.narrow(0, 1, 1).unwrap(), 1e-5, 1e-5, "p2 pair n3");

        let Some(dev) = gpu().filter(|&d| folo_core::backend::computes_f16(d)) else { return };
        let mut gate = PredictiveFusionGate::new([16, 24, 24], &mut Rng::seed(1301)).unwrap();
        {
            let _ng = no_grad();
            for g in [&gate.p3.gamma, &gate.p4.gamma, &gate.p5.gamma] {
                g.copy_from(&Tensor::randn(g.dims(), 0.0, 0.4, &mut rng)).unwrap();
            }
        }
        gate.to_device(dev).unwrap();
        let mk = |s: [usize; 4], rng: &mut Rng| {
            Tensor::randn(s, 0.0, 1.0, rng)
                .to_device(dev)
                .unwrap()
                .to_dtype(DType::F16)
                .unwrap()
                .requires_grad_()
        };
        let n = OmniNeckFeatures {
            n2: None,
            n3: mk([2, 16, 32, 32], &mut rng),
            n4: mk([2, 24, 4, 4], &mut rng),
            n5: mk([2, 24, 2, 2], &mut rng),
        };
        let f = FuturePyramid {
            f3: mk([2, 16, 32, 32], &mut rng),
            f4: mk([2, 24, 4, 4], &mut rng),
            f5: mk([2, 24, 2, 2], &mut rng),
        };
        let fused = with_autocast(true, || gate.forward(&n, &f).unwrap());
        assert_eq!(
            (fused.n3.dtype(), fused.n4.dtype(), fused.n5.dtype()),
            (DType::F16, DType::F16, DType::F16)
        );
        let sq = |t: &Tensor| t.to_dtype(DType::F32).unwrap().square().unwrap().mean_all().unwrap();
        let grads = sq(&fused.n3)
            .add(&sq(&fused.n4))
            .unwrap()
            .add(&sq(&fused.n5))
            .unwrap()
            .mul_scalar(65_536.0)
            .unwrap()
            .backward()
            .unwrap();
        for p in [&gate.p3.gamma, &gate.p4.gamma, &gate.p5.gamma] {
            let g = grads.get(p).unwrap();
            let v = to_cpu_f32(g);
            assert!(
                g.dtype() == DType::F32 && v.iter().all(|x| x.is_finite()) && v.iter().any(|x| x.abs() > 0.0)
            );
        }
    }
}

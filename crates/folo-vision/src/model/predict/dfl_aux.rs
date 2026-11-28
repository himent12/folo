//! Per-anchor DFL auxiliary statistics (side precisions, scale-free bin precisions, and mean 4-side Shannon
//! entropy) computed on the host or deferred on a GPU via [`DflAuxOutputs`], plus single-anchor [`dfl_box`]
//! decoding.

use folo_core::{DType, Tensor, no_grad};
use folo_nn::{Error, Result};
use rayon::prelude::*;

use crate::boxes::Xyxy;
use crate::decode::{
    bin_precision, dist2bbox, side_precision, softmax_expectation, softmax_moments,
    softmax_moments_and_entropy,
};
use crate::model::lazy_gpu::device_bins;
use crate::model::{HeadMode, HeadOutput};
use crate::nms::{DflInputs, NmsConfig};

/// Which per-anchor DFL side statistics a post-processing configuration needs (`o2m` head only).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct DflWants {
    pub(crate) side: bool,
    pub(crate) bin: bool,
    pub(crate) ent: bool,
}

impl DflWants {
    #[inline]
    pub(crate) fn moments(self) -> bool {
        self.side || self.bin
    }

    #[inline]
    pub(crate) fn any_stats(self) -> bool {
        self.side || self.bin || self.ent
    }
}

/// Host-side per-batch DFL and anchor metadata for post-processing ([`DflInputs`]).
#[derive(Default)]
pub(crate) struct DflAux {
    pub(crate) precision: Option<Vec<Vec<[f32; 4]>>>,
    pub(crate) bin_precision: Option<Vec<Vec<[f32; 4]>>>,
    pub(crate) entropy: Option<Vec<Vec<f32>>>,
    pub(crate) strides: Option<Vec<f32>>,
}

impl DflAux {
    pub(crate) fn inputs(&self, img: usize) -> DflInputs<'_> {
        DflInputs {
            precision: self.precision.as_ref().map(|p| p[img].as_slice()),
            bin_precision: self.bin_precision.as_ref().map(|p| p[img].as_slice()),
            entropy: self.entropy.as_ref().map(|e| e[img].as_slice()),
            strides: self.strides.as_deref(),
        }
    }
}

/// Device-or-host DFL auxiliary outputs: on a GPU, [`HeadOutput::dfl_aux_outputs`] encodes the stats tensor on the
/// forward thread and [`DflAuxOutputs::download`] reads it back on the post-processing thread so GPU forward
/// passes do not stall waiting on DFL readback.
pub(crate) enum DflAuxOutputs {
    Host(DflAux),
    Device { stats: Option<Tensor>, wants: DflWants, strides: Vec<f32>, keep_strides: bool, a: usize },
}

impl DflAuxOutputs {
    /// Device stats tensor that needs downloading, if any (`None` on CPU or when `a == 0`).
    pub(crate) fn device_stats_tensor(&self) -> Option<&Tensor> {
        match self {
            DflAuxOutputs::Device { stats: Some(t), a, .. } if *a > 0 => Some(t),
            _ => None,
        }
    }

    pub(crate) fn download(self) -> Result<DflAux> {
        self.finish_with_stats(None)
    }

    /// Finish unpacking using a pre-downloaded `raw` stats buffer, or download on demand when `None`.
    pub(crate) fn finish_with_stats(self, raw: Option<Vec<f32>>) -> Result<DflAux> {
        let DflAuxOutputs::Device { stats, wants, strides, keep_strides, a } = self else {
            return Ok(match self {
                DflAuxOutputs::Host(aux) => aux,
                DflAuxOutputs::Device { .. } => unreachable!(),
            });
        };
        let Some(t) = stats else {
            return Ok(DflAux { strides: keep_strides.then_some(strides), ..DflAux::default() });
        };
        if a == 0 {
            let b = t.dims()[0];
            return Ok(DflAux {
                precision: wants.side.then(|| vec![Vec::new(); b]),
                bin_precision: wants.bin.then(|| vec![Vec::new(); b]),
                entropy: wants.ent.then(|| vec![Vec::new(); b]),
                strides: keep_strides.then_some(strides),
            });
        }
        let raw = match raw {
            Some(v) => v,
            None => t.to_vec::<f32>()?,
        };
        let ch = dfl_stats_channels(wants.moments(), wants.ent);
        let precision = wants.side.then(|| {
            raw.chunks_exact(ch * a)
                .map(|img| (0..a).map(|j| precision_from_moments(img, a, j, strides[j])).collect())
                .collect()
        });
        let bin_precision = wants.bin.then(|| {
            raw.chunks_exact(ch * a)
                .map(|img| (0..a).map(|j| bin_precision_from_moments(img, a, j)).collect())
                .collect()
        });
        let entropy = wants.ent.then(|| {
            raw.chunks_exact(ch * a)
                .map(|img| (0..a).map(|j| entropy_from_stats(img, a, j, wants.moments())).collect())
                .collect()
        });
        Ok(DflAux { precision, bin_precision, entropy, strides: keep_strides.then_some(strides) })
    }
}

/// The DFL decode of one anchor (MODEL.md §6.4) with the functions of [`crate::decode::decode_head`]: `read(i)`
/// is its raw box output `i` (`side · reg_max + bin`), `bins` is `reg_max` long scratch. Computes any requested
/// side precisions, scale-free bin precisions and mean 4-side Shannon entropy from the same softmax pass.
#[allow(clippy::type_complexity)]
pub(crate) fn dfl_box(
    bins: &mut [f32],
    read: impl Fn(usize) -> f32,
    point: [f32; 2],
    stride: f32,
    wants: DflWants,
) -> (Xyxy, Option<[f32; 4]>, Option<[f32; 4]>, Option<f32>) {
    let rm = bins.len();
    let (mut d, mut p, mut bp, mut ent_sum) = ([0f32; 4], [0f32; 4], [0f32; 4], 0.0f32);
    let moments = wants.moments();
    for side in 0..4 {
        for (k, v) in bins.iter_mut().enumerate() {
            *v = read(side * rm + k);
        }
        if wants.ent {
            // `(mean, var)` is bit-for-bit identical to `softmax_moments` / `softmax_expectation`.
            let (mean, var, ent) = softmax_moments_and_entropy(bins);
            d[side] = mean;
            ent_sum += ent;
            if wants.side {
                p[side] = side_precision(mean, var, stride);
            }
            if wants.bin {
                bp[side] = bin_precision(mean, var);
            }
        } else if moments {
            // The mean is the expectation of `decode::softmax_expectation`, bit for bit.
            let (mean, var) = softmax_moments(bins);
            d[side] = mean;
            if wants.side {
                p[side] = side_precision(mean, var, stride);
            }
            if wants.bin {
                bp[side] = bin_precision(mean, var);
            }
        } else {
            d[side] = softmax_expectation(bins);
        }
    }
    (
        dist2bbox(d, point).scale(stride, stride),
        wants.side.then_some(p),
        wants.bin.then_some(bp),
        wants.ent.then_some(0.25 * ent_sum),
    )
}

impl HeadOutput {
    /// Which DFL side statistics `nms` needs on this output's branch (`o2m` only).
    pub(super) fn dfl_wants(&self, nms: &NmsConfig) -> DflWants {
        if self.mode != HeadMode::O2m {
            return DflWants::default();
        }
        DflWants {
            side: nms.fusion.wants_side_precision(),
            bin: nms.score.wants_bin_precisions(),
            ent: nms.score.wants_dfl_entropy(),
        }
    }

    /// Whether `nms` uses per-anchor strides on this output's branch (`o2m` only).
    pub(super) fn wants_strides(&self, nms: &NmsConfig) -> bool {
        nms.score.wants_strides() && self.mode == HeadMode::O2m
    }

    /// Host-ready DFL and anchor metadata for `nms`, computed in one pass / single device download.
    pub(crate) fn dfl_aux_for(&self, nms: &NmsConfig) -> Result<DflAux> {
        self.dfl_aux_outputs(nms)?.download()
    }

    /// DFL and anchor metadata for `nms`, deferring GPU readback to [`DflAuxOutputs::download`] so callers like
    /// [`crate::val::validate`] can download on their post-processing thread without stalling the forward thread.
    pub(crate) fn dfl_aux_outputs(&self, nms: &NmsConfig) -> Result<DflAuxOutputs> {
        self.dfl_aux_outputs_for(self.dfl_wants(nms), self.wants_strides(nms))
    }

    fn dfl_aux_outputs_for(&self, wants: DflWants, keep_strides: bool) -> Result<DflAuxOutputs> {
        if !wants.any_stats() {
            return Ok(DflAuxOutputs::Host(DflAux {
                strides: keep_strides.then(|| self.anchors.strides.clone()),
                ..DflAux::default()
            }));
        }
        let _g = no_grad();
        let (b, a, rm) = (self.batch(), self.num_anchors(), self.reg_max);
        if self.box_raw.dims() != [b, 4 * rm, a] {
            return Err(Error::Invalid(format!(
                "HeadOutput: box_raw {:?} does not match {a} anchors",
                self.box_raw.dims()
            )));
        }
        if a == 0 {
            return Ok(DflAuxOutputs::Host(DflAux {
                precision: wants.side.then(|| vec![Vec::new(); b]),
                bin_precision: wants.bin.then(|| vec![Vec::new(); b]),
                entropy: wants.ent.then(|| vec![Vec::new(); b]),
                strides: keep_strides.then(|| self.anchors.strides.clone()),
            }));
        }
        if !self.box_raw.device().is_cpu() {
            let k = wants.moments().then(|| device_bins(self.box_raw.device(), rm)).transpose()?;
            let stats = Some(dfl_stats_with(&self.box_raw, rm, k.as_ref(), wants.moments(), wants.ent)?);
            let strides = if wants.side || keep_strides { self.anchors.strides.clone() } else { Vec::new() };
            return Ok(DflAuxOutputs::Device { stats, wants, strides, keep_strides, a });
        }
        let strides = &self.anchors.strides;
        let reg = self.box_raw.to_dtype(DType::F32)?.to_vec::<f32>()?;
        let per_img: Vec<_> = reg
            .par_chunks_exact(4 * rm * a)
            .map(|rg| {
                let mut row = vec![0f32; 4 * rm];
                let mut sp = wants.side.then(|| Vec::with_capacity(a));
                let mut bp = wants.bin.then(|| Vec::with_capacity(a));
                let mut en = wants.ent.then(|| Vec::with_capacity(a));
                for j in 0..a {
                    for (k, v) in row.iter_mut().enumerate() {
                        *v = rg[k * a + j];
                    }
                    let stride = strides[j];
                    let (mut s_arr, mut b_arr, mut ent_sum) = ([0f32; 4], [0f32; 4], 0.0f32);
                    for side in 0..4 {
                        let sl = &row[side * rm..(side + 1) * rm];
                        let (mean, var) = if wants.ent {
                            let (m, v, h) = softmax_moments_and_entropy(sl);
                            ent_sum += h;
                            (m, v)
                        } else {
                            softmax_moments(sl)
                        };
                        if wants.side {
                            s_arr[side] = side_precision(mean, var, stride);
                        }
                        if wants.bin {
                            b_arr[side] = bin_precision(mean, var);
                        }
                    }
                    if let Some(v) = sp.as_mut() {
                        v.push(s_arr);
                    }
                    if let Some(v) = bp.as_mut() {
                        v.push(b_arr);
                    }
                    if let Some(v) = en.as_mut() {
                        v.push(0.25 * ent_sum);
                    }
                }
                (sp, bp, en)
            })
            .collect();
        let mut precision = wants.side.then(|| Vec::with_capacity(per_img.len()));
        let mut bin_precision = wants.bin.then(|| Vec::with_capacity(per_img.len()));
        let mut entropy = wants.ent.then(|| Vec::with_capacity(per_img.len()));
        for (s, b, e) in per_img {
            if let (Some(v), Some(x)) = (precision.as_mut(), s) {
                v.push(x);
            }
            if let (Some(v), Some(x)) = (bin_precision.as_mut(), b) {
                v.push(x);
            }
            if let (Some(v), Some(x)) = (entropy.as_mut(), e) {
                v.push(x);
            }
        }
        Ok(DflAuxOutputs::Host(DflAux {
            precision,
            bin_precision,
            entropy,
            strides: keep_strides.then(|| self.anchors.strides.clone()),
        }))
    }

    /// Per image, every anchor's side precisions for DFL evidence fusion (`[A]`,
    /// [`crate::decode::side_precision`] of each side's DFL distribution at the anchor's stride). CPU outputs are
    /// read on the host; on another device the two softmax moments of every side are computed there
    /// ([`HeadOutput::moments_on_device`]) and only they are downloaded.
    pub fn side_precisions(&self) -> Result<Vec<Vec<[f32; 4]>>> {
        let wants = DflWants { side: true, bin: false, ent: false };
        Ok(self.dfl_aux_outputs_for(wants, false)?.download()?.precision.expect("side precisions requested"))
    }

    /// `[B, 8, A]` on the outputs' device: per side `(l, t, r, b)` the mean, then per side the second moment, of
    /// the DFL softmax over the bin indices (bins and bins², f32): what [`HeadOutput::side_precisions`] downloads
    /// instead of the `4 · reg_max` logits.
    pub fn moments_on_device(&self) -> Result<Tensor> {
        dfl_moments(&self.box_raw, self.reg_max)
    }
}

/// [`HeadOutput::moments_on_device`] of raw box outputs `box_raw` (`[B, 4 · reg_max, A]`, on any device). For
/// `A > 1` every op runs column by column (an anchor's values read its own logits only, in the same order for
/// any `A`), so any such `box_raw` holding an anchor's logits gives that anchor the same bits.
pub(crate) fn dfl_moments(box_raw: &Tensor, rm: usize) -> Result<Tensor> {
    let k = device_bins(box_raw.device(), rm)?;
    dfl_stats_with(box_raw, rm, Some(&k), true, false)
}

/// The `[2 · reg_max]` bin values [`dfl_moments`] weighs the distribution with: `i`, then `i²`.
pub(crate) fn moment_bins(rm: usize) -> Result<Tensor> {
    let mut k = Vec::with_capacity(2 * rm);
    k.extend((0..rm).map(|i| i as f32));
    k.extend((0..rm).map(|i| (i * i) as f32));
    Ok(Tensor::from_vec(k, [2 * rm])?)
}

/// Channel count of [`dfl_stats_with`]: 8 (`mean(4), m2(4)`), 1 (`ent`), or 9 (`mean(4), m2(4), ent`).
#[inline]
pub(crate) fn dfl_stats_channels(want_moments: bool, want_ent: bool) -> usize {
    (if want_moments { 8 } else { 0 }) + usize::from(want_ent)
}

/// Per-anchor DFL statistics on `box_raw`'s device (`[B, 4 · reg_max, A]` → `[B, ch, A]`): moments (`8`), mean
/// 4-side Shannon entropy (`1`), or both (`9`), reusing one `softmax(2)` pass. For `A > 1` every op runs column by
/// column, matching dense bits across any column subset.
pub(crate) fn dfl_stats_with(
    box_raw: &Tensor,
    rm: usize,
    k: Option<&Tensor>,
    want_moments: bool,
    want_ent: bool,
) -> Result<Tensor> {
    let _g = no_grad();
    debug_assert!(want_moments || want_ent);
    if let Some(fused) = folo_gpu::detect::dfl_stats(box_raw, rm, want_moments, want_ent)? {
        return Ok(fused);
    }
    let (b, a) = (box_raw.dims()[0], box_raw.dims()[2]);
    let p = box_raw.to_dtype(DType::F32)?.reshape([b, 4, rm, a])?.softmax(2)?;
    let ent = if want_ent {
        Some(p.mul(&p.clamp(1e-12, 1.0)?.log()?)?.sum([1, 2], false)?.mul_scalar(-0.25)?.unsqueeze(1)?)
    } else {
        None
    };
    if !want_moments {
        return Ok(ent.expect("dfl_stats_with: want_ent"));
    }
    let k = k.expect("dfl_stats_with: moments need moment_bins");
    let bins = k.narrow(0, 0, rm)?.reshape([1, 1, rm, 1])?;
    let bins2 = k.narrow(0, rm, rm)?.reshape([1, 1, rm, 1])?;
    let mean = p.mul(&bins)?.sum(2, false)?;
    let m2 = p.mul(&bins2)?.sum(2, false)?;
    match ent {
        Some(e) => Ok(Tensor::cat(&[&mean, &m2, &e], 1)?),
        None => Ok(Tensor::cat(&[&mean, &m2], 1)?),
    }
}

/// The side precisions of anchor `j` from one image's [`dfl_stats_with`] values (`[8|9, A]`).
pub(crate) fn precision_from_moments(img: &[f32], a: usize, j: usize, stride: f32) -> [f32; 4] {
    std::array::from_fn(|side| {
        let mean = img[side * a + j];
        let var = (img[(4 + side) * a + j] - mean * mean).max(0.0);
        side_precision(mean, var, stride)
    })
}

/// The scale-free bin precisions of anchor `j` from one image's [`dfl_stats_with`] values (`[8|9, A]`).
pub(crate) fn bin_precision_from_moments(img: &[f32], a: usize, j: usize) -> [f32; 4] {
    std::array::from_fn(|side| {
        let mean = img[side * a + j];
        let var = (img[(4 + side) * a + j] - mean * mean).max(0.0);
        bin_precision(mean, var)
    })
}

/// The mean 4-side Shannon entropy (nats) of anchor `j` from one image's [`dfl_stats_with`] values (`[1|9, A]`).
pub(crate) fn entropy_from_stats(img: &[f32], a: usize, j: usize, with_moments: bool) -> f32 {
    let v = img[(if with_moments { 8 } else { 0 }) * a + j];
    if v.is_finite() { v.max(0.0) } else { f32::NAN }
}

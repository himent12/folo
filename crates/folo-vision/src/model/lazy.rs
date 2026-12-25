//! Candidate-first prediction (docs/MODEL.md §9.5): the head's class branches run densely, the candidates are
//! read straight from each level's class map, and the box branch runs only where a candidate needs a box.
//!
//! The box branch (`conv0`, `conv1`: 3×3, `out`: 1×1) and the class branch are independent functions of the same
//! level feature, so the class scores, and with them the candidate set, are the dense forward's. A candidate's
//! box needs `out` at its own pixel, `conv1` at that pixel and `conv0` on the input patch `conv1` reads (that
//! pixel's 3×3 receptive field, or the full 6×6 patch of its 4×4 tile when `conv1` may take Winograd F(4×4)). The
//! 3×3 convs run through [`Tensor::conv2d_act_at_tiles`] (and 1×1 `out` through [`Tensor::conv2d_act_at`]), which
//! on the CPU compute only the Winograd 2×2 or 4×4 tiles (and 1×1 columns) that hold a site with the dense conv's
//! own arithmetic, and whose site values depend only on that patch: every value a candidate reads is then the dense
//! forward's, and every box is the dense path's bit for bit.

use folo_core::{DType, Device, Tensor, no_grad, with_no_grad};
use folo_nn::{ConvBnAct, Forward, Module, Result};
use rayon::prelude::*;

use super::FoloModel;
use super::attn_simd::with_stack_or_heap;
use super::head::{HeadLevel, HeadMode};
use super::predict::{
    CPU_DECODE_BLOCK, DflWants, Found, bin_precision_from_moments, dfl_box, entropy_from_stats,
    finish_candidates, precision_from_moments, single_label_block,
};
use crate::nms::{Candidate, Detection, DflInputs, NmsConfig, class_allowed};

/// One image's candidates from [`FoloModel::predict_candidates`], in anchor order.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ImageCandidates {
    /// The candidates that [`FoloModel::finish_candidates`] can keep, with their boxes.
    pub cands: Vec<Candidate>,
    /// With DFL evidence fusion (`NmsConfig::fusion.wants_side_precision()`, i.e. `Dfl` or `Sebf`, on an `o2m`
    /// head): each candidate's side precisions, parallel to `cands`, the dense path's bit for bit. `None` otherwise.
    pub precisions: Option<Vec<[f32; 4]>>,
    /// With DFL consensus scoring (`NmsConfig::score == ScoreRule::DflConsensus`, an `o2m` head): each candidate's
    /// scale-free bin precisions, parallel to `cands`, the dense path's bit for bit. `None` otherwise.
    pub bin_precisions: Option<Vec<[f32; 4]>>,
    /// For an `o2m` head with a score rule that requests DFL entropy, each
    /// candidate's mean 4-side DFL Shannon entropy in nats, parallel to `cands`. `None` otherwise.
    pub entropies: Option<Vec<f32>>,
    /// For an `o2m` head with a score rule that requests strides, this holds
    /// each candidate's anchor stride in input pixels, parallel to `cands`. `None` otherwise.
    pub strides: Option<Vec<f32>>,
}

impl ImageCandidates {
    pub(crate) fn with_capacity(cap: usize, wants: DflWants, want_strides: bool) -> Self {
        ImageCandidates {
            cands: Vec::with_capacity(cap),
            precisions: wants.side.then(|| Vec::with_capacity(cap)),
            bin_precisions: wants.bin.then(|| Vec::with_capacity(cap)),
            entropies: wants.ent.then(|| Vec::with_capacity(cap)),
            strides: want_strides.then(|| Vec::with_capacity(cap)),
        }
    }

    pub(crate) fn empty(wants: DflWants, want_strides: bool) -> Self {
        Self::with_capacity(0, wants, want_strides)
    }

    pub(crate) fn push_cand(
        &mut self,
        cand: Candidate,
        p: Option<[f32; 4]>,
        bp: Option<[f32; 4]>,
        ent: Option<f32>,
        stride: f32,
    ) {
        self.cands.push(cand);
        self.precisions.iter_mut().zip(p).for_each(|(v, x)| v.push(x));
        self.bin_precisions.iter_mut().zip(bp).for_each(|(v, x)| v.push(x));
        self.entropies.iter_mut().zip(ent).for_each(|(v, x)| v.push(x));
        if let Some(sv) = self.strides.as_mut() {
            sv.push(stride);
        }
    }

    pub(crate) fn extend_from(&mut self, other: ImageCandidates) {
        self.cands.extend(other.cands);
        self.precisions.iter_mut().zip(other.precisions).for_each(|(a, b)| a.extend(b));
        self.bin_precisions.iter_mut().zip(other.bin_precisions).for_each(|(a, b)| a.extend(b));
        self.entropies.iter_mut().zip(other.entropies).for_each(|(a, b)| a.extend(b));
        self.strides.iter_mut().zip(other.strides).for_each(|(a, b)| a.extend(b));
    }

    /// Populate `precisions`, `bin_precisions`, and `entropies` from a `[ch, cols]` device DFL-stats slice.
    pub(crate) fn fill_stats_from_moments(
        &mut self,
        img: &[f32],
        cols: usize,
        wants: DflWants,
        mut col_and_stride: impl FnMut(usize, &Candidate) -> Result<(usize, f32)>,
    ) -> Result<()> {
        let n = self.cands.len();
        let mut prec = wants.side.then(|| Vec::with_capacity(n));
        let mut bprec = wants.bin.then(|| Vec::with_capacity(n));
        let mut ent = wants.ent.then(|| Vec::with_capacity(n));
        for (m, c) in self.cands.iter().enumerate() {
            let (j, stride) = col_and_stride(m, c)?;
            if let Some(p) = prec.as_mut() {
                p.push(precision_from_moments(img, cols, j, stride));
            }
            if let Some(bp) = bprec.as_mut() {
                bp.push(bin_precision_from_moments(img, cols, j));
            }
            if let Some(ev) = ent.as_mut() {
                ev.push(entropy_from_stats(img, cols, j, wants.moments()));
            }
        }
        (self.precisions, self.bin_precisions, self.entropies) = (prec, bprec, ent);
        Ok(())
    }

    pub(crate) fn finish(&self, mode: HeadMode, nms: &NmsConfig) -> Vec<Detection> {
        let dfl = DflInputs {
            precision: self.precisions.as_deref(),
            bin_precision: self.bin_precisions.as_deref(),
            entropy: self.entropies.as_deref(),
            strides: self.strides.as_deref(),
            iou_logits: None,
        };
        finish_candidates(mode, &self.cands, dfl, nms)
    }

    pub(crate) fn merge_levels(
        boxed: &[Vec<ImageCandidates>],
        b: usize,
        wants: DflWants,
        want_strides: bool,
        margin: u32,
    ) -> Vec<ImageCandidates> {
        (0..b)
            .map(|i| ImageCandidates {
                cands: boxed
                    .iter()
                    .flat_map(|lv| lv[i].cands.iter())
                    .map(|c| Candidate { bbox: c.bbox.remove_dfl_margin(margin), ..*c })
                    .collect(),
                precisions: wants.side.then(|| {
                    boxed.iter().flat_map(|lv| lv[i].precisions.iter().flatten().copied()).collect()
                }),
                bin_precisions: wants.bin.then(|| {
                    boxed.iter().flat_map(|lv| lv[i].bin_precisions.iter().flatten().copied()).collect()
                }),
                entropies: wants
                    .ent
                    .then(|| boxed.iter().flat_map(|lv| lv[i].entropies.iter().flatten().copied()).collect()),
                strides: want_strides
                    .then(|| boxed.iter().flat_map(|lv| lv[i].strides.iter().flatten().copied()).collect()),
            })
            .collect()
    }
}

/// Extract per-image single-label candidates from one level's `[B, nc, h, w]` class logits map.
pub(crate) fn extract_cls_candidates(
    cls: &Tensor,
    b: usize,
    a: usize,
    nc: usize,
    conf: f32,
) -> Result<Vec<Vec<Found>>> {
    if a == 0 || nc == 0 {
        return Ok(vec![Vec::new(); b]);
    }
    Ok(cls.with_f32_slice(|cl| {
        (0..b).into_par_iter().map(|i| level_candidates(&cl[i * nc * a..(i + 1) * nc * a], a, conf)).collect()
    })?)
}

/// Shared CPU candidate-first pipeline over 3 feature levels for both `FoloModel` and `FoloV2Model`.
pub(crate) fn predict_candidates_cpu_levels(
    feats: &[Tensor; 3],
    b: usize,
    mode: HeadMode,
    nms: &NmsConfig,
    margin: u32,
    class_level: impl Fn(usize, &Tensor, f32) -> Result<Vec<Vec<Found>>> + Sync,
    box_level: impl Fn(usize, &Tensor, &[Vec<Found>], usize, DflWants, bool) -> Result<Vec<ImageCandidates>>
    + Sync,
) -> Result<Vec<ImageCandidates>> {
    let wants = DflWants::for_mode(mode, nms);
    let want_strides = DflWants::wants_strides(mode, nms);
    let cand_conf = nms.candidate_conf_for(mode);
    let hw = [
        feats[0].dims()[2] * feats[0].dims()[3],
        feats[1].dims()[2] * feats[1].dims()[3],
        feats[2].dims()[2] * feats[2].dims()[3],
    ];
    let offsets = [0, hw[0], hw[0] + hw[1]];
    let found: Vec<Vec<Vec<Found>>> = (0..3)
        .into_par_iter()
        .map(|l| with_no_grad(|| class_level(l, &feats[l], cand_conf)))
        .collect::<Result<_>>()?;
    let mut need: [Vec<Vec<Found>>; 3] = Default::default();
    let mut found: Vec<_> = found.into_iter().map(Vec::into_iter).collect();
    for _ in 0..b {
        let per_level = [0, 1, 2].map(|l| found[l].next().unwrap_or_default());
        for (l, v) in needing_boxes(per_level, offsets, mode, nms).into_iter().enumerate() {
            need[l].push(v);
        }
    }
    if need.iter().all(|lv| lv.iter().all(Vec::is_empty)) {
        return Ok(vec![ImageCandidates::empty(wants, want_strides); b]);
    }
    let boxed: Vec<Vec<ImageCandidates>> = (0..3)
        .into_par_iter()
        .map(|l| with_no_grad(|| box_level(l, &feats[l], &need[l], offsets[l], wants, want_strides)))
        .collect::<Result<_>>()?;
    Ok(ImageCandidates::merge_levels(&boxed, b, wants, want_strides, margin))
}

/// Build sparse `(sites, field)` index tensors for one level's box branch, returning `Ok(None)` when
/// `>= 2/3` of `conv0`'s receptive field is active (in which case running the dense box branch avoids
/// sparse-tile overhead and is bit-identical).
pub(crate) fn build_sparse_sites_and_field(
    need: &[Vec<Found>],
    b: usize,
    h: usize,
    w: usize,
    tile: usize,
) -> Result<Option<(Tensor, Tensor)>> {
    let hw = h * w;
    let mut sites = Vec::new();
    let mut field = vec![false; b * hw];
    for (i, v) in need.iter().enumerate() {
        for &(j, _, _) in v {
            let j = j as usize;
            sites.push((i * hw + j) as u32);
            let (by, bx) = ((j / w) / tile * tile, (j % w) / tile * tile);
            let (y_lo, y_hi) = (by.saturating_sub(1), (by + tile + 1).min(h));
            let (x_lo, x_hi) = (bx.saturating_sub(1), (bx + tile + 1).min(w));
            for y in y_lo..y_hi {
                field[i * hw + y * w + x_lo..i * hw + y * w + x_hi].fill(true);
            }
        }
    }
    let field: Vec<u32> = (0..b * hw).filter(|&p| field[p]).map(|p| p as u32).collect();
    if field.len() * 3 >= 2 * b * hw {
        return Ok(None);
    }
    let (n1, n0) = (sites.len(), field.len());
    Ok(Some((Tensor::from_vec(sites, [n1])?, Tensor::from_vec(field, [n0])?)))
}

/// Shared CPU sparse-or-dense box branch execution and DFL decode for one level (`FoloModel` and `FoloV2Model`).
///
/// `conv1_3x3_channels` is `Some((c_in, c_out))` when `conv1` is a dense `3×3` stride-1 pad-1 dilation-1
/// single-group conv (matching [`folo_core::cpu::uses_winograd4_3x3`]), or `None` otherwise.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_box_branch_at(
    x: &Tensor,
    need: &[Vec<Found>],
    rm: usize,
    stride: u32,
    offset: usize,
    wants: DflWants,
    want_strides: bool,
    conv1_3x3_channels: Option<(usize, usize)>,
    run_dense: impl FnOnce() -> Result<Tensor>,
    run_sparse: impl FnOnce(&Tensor, &Tensor) -> Result<Tensor>,
) -> Result<Vec<ImageCandidates>> {
    let (b, _, h, w) = x.dims4()?;
    let (hw, st) = (h * w, stride as f32);
    if need.iter().all(Vec::is_empty) {
        return Ok(vec![ImageCandidates::empty(wants, want_strides); b]);
    }
    let tile = match conv1_3x3_channels {
        None => 1,
        Some((c_in, c_out)) if folo_core::cpu::uses_winograd4_3x3(c_in, c_out, h, w) => 4,
        Some(_) => 2,
    };
    let raw = match build_sparse_sites_and_field(need, b, h, w, tile)? {
        Some((sites, field)) => run_sparse(&sites, &field)?,
        None => run_dense()?,
    };
    let per = 4 * rm * hw;
    Ok(raw.with_f32_slice(|rg| {
        need.iter()
            .enumerate()
            .map(|(i, v)| {
                let rg = &rg[i * per..(i + 1) * per];
                with_stack_or_heap::<f32, 16, _>(rm, 0.0, |bins| {
                    let mut out = ImageCandidates::with_capacity(v.len(), wants, want_strides);
                    for &(j, class, score) in v {
                        let (j, k) = (j as usize, offset + j as usize);
                        let point = [(j % w) as f32 + 0.5, (j / w) as f32 + 0.5];
                        let (bbox, p, bp, ent) = dfl_box(bins, |r| rg[r * hw + j], point, st, wants);
                        out.push_cand(Candidate { anchor: k as u32, class, score, bbox }, p, bp, ent, st);
                    }
                    out
                })
            })
            .collect()
    })?)
}

/// `c` (a fused `Conv` block) at the output sites `at` ([`Tensor::conv2d_act_at_tiles`]).
fn conv_at(c: &ConvBnAct, x: &Tensor, at: &Tensor) -> Result<Tensor> {
    debug_assert!(c.is_fused(), "candidate-first prediction needs a fused model");
    let p = c.conv.config().params();
    Ok(x.conv2d_act_at_tiles(&c.conv.weight, c.conv.bias.as_ref(), &p, c.act.unary_op(), at)?)
}

/// The single-label candidates of one image's level map `cl` (`[nc, a]`), in anchor order, in blocks of
/// [`CPU_DECODE_BLOCK`] anchors on the rayon pool (the dense path's split, so the same result).
pub(super) fn level_candidates(cl: &[f32], a: usize, conf: f32) -> Vec<Found> {
    let blocks = a.div_ceil(CPU_DECODE_BLOCK);
    let parts: Vec<Vec<Found>> = (0..blocks)
        .into_par_iter()
        .map(|t| {
            let mut v = Vec::new();
            single_label_block(
                cl,
                a,
                t * CPU_DECODE_BLOCK,
                ((t + 1) * CPU_DECODE_BLOCK).min(a),
                conf,
                &mut v,
            );
            v
        })
        .collect();
    parts.concat()
}

/// Of one image's candidates `found[level]` (in anchor order), the ones that need a box, in anchor order: those
/// [`finish_candidates`] can keep. `o2m`: every candidate of an allowed class (NMS drops the others first).
/// `o2o`: of the `max_det` best by score, then anchor (§6.6, ties by anchor), those of an allowed class (the
/// class filter runs after the selection). `offsets[level]` is the level's first anchor.
pub(super) fn needing_boxes(
    found: [Vec<Found>; 3],
    offsets: [usize; 3],
    mode: HeadMode,
    nms: &NmsConfig,
) -> [Vec<Found>; 3] {
    let allowed = |f: &Found| class_allowed(nms, f.1);
    match mode {
        HeadMode::O2m => found.map(|v| {
            v.into_iter()
                .filter(|f| nms.score_passes(f.2, nms.candidate_conf_for_class(f.1)) && allowed(f))
                .collect()
        }),
        HeadMode::O2o => {
            // MODEL.md §6.6: rank the top `max_det` raw anchors first (every anchor passing `min_conf`), then
            // filter by per-class threshold and `class_allowed`, matching `topk_detections` bit for bit.
            let min_conf = nms.min_conf();
            let mut all: Vec<(f32, usize, usize, Found)> = Vec::new();
            for (l, v) in found.iter().enumerate() {
                all.extend(
                    v.iter()
                        .filter(|f| nms.score_passes(f.2, min_conf))
                        .map(|f| (f.2, offsets[l] + f.0 as usize, l, *f)),
                );
            }
            let rank = |x: &(f32, usize, usize, Found), y: &(f32, usize, usize, Found)| {
                y.0.total_cmp(&x.0).then(x.1.cmp(&y.1))
            };
            if all.len() > nms.max_det {
                if nms.max_det == 0 {
                    all.clear();
                } else {
                    all.select_nth_unstable_by(nms.max_det - 1, rank);
                    all.truncate(nms.max_det);
                }
            }
            all.sort_unstable_by_key(|x| x.1);
            let mut out: [Vec<Found>; 3] = Default::default();
            for (_, _, l, f) in all
                .into_iter()
                .filter(|x| nms.score_passes(x.3.2, nms.conf_for_class(x.3.1)) && allowed(&x.3))
            {
                out[l].push(f);
            }
            out
        }
    }
}

impl FoloModel {
    /// Whether [`FoloModel::predict_candidates`] serves an input on `device` with the settings `nms`: a fused
    /// model in eval mode, on the CPU in `F32` or on a GPU (excluding DX12 software adapters where WARP crashes
    /// in site kernels), single-label (multi-label validation at `conf = 0.001` passes thousands of anchors per
    /// image and stays on the dense path).
    pub fn candidates_first_applies(&self, device: Device, nms: &NmsConfig) -> bool {
        self.fused
            && !self.is_training()
            && !nms.multi_label
            && !nms.has_iou_rank_table()
            && !super::lazy_gpu::is_dx12_software_adapter(device)
            && (!device.is_cpu() || self.dtype() == DType::F32)
    }

    /// Candidate-first prediction (MODEL.md §9.5) of a `[B, 3, H, W]` batch with the [`FoloModel::head_mode`]
    /// branch: per image the candidates that [`FoloModel::finish_candidates`] can keep, with their boxes, in
    /// anchor order, each bit for bit the record the dense path ([`HeadOutput::detections`] on the same device)
    /// makes for that anchor. The backbone, the neck and the class branches run densely; the box branch only at
    /// the candidates; the dense raw outputs ([`HeadOutput`]) are never made (on a GPU, only for an image with
    /// more candidates than [`GPU_SITE_SLOTS`] on some level). Fails unless
    /// [`FoloModel::candidates_first_applies`].
    ///
    /// [`GPU_SITE_SLOTS`]: super::lazy_gpu::GPU_SITE_SLOTS
    ///
    /// [`HeadOutput`]: super::HeadOutput
    /// [`HeadOutput::detections`]: super::HeadOutput::detections
    pub fn predict_candidates(&self, x: &Tensor, nms: &NmsConfig) -> Result<Vec<ImageCandidates>> {
        if !self.candidates_first_applies(x.device(), nms) {
            return Err(folo_nn::Error::Invalid(
                "FoloModel::predict_candidates needs a fused model in eval mode (F32 on the CPU), single-label"
                    .into(),
            ));
        }
        if !x.device().is_cpu() {
            return self.predict_candidates_gpu(x, nms);
        }
        folo_core::cpu::in_pool(|| {
            let _g = no_grad();
            let _ = self.check_input(x)?;
            let feats = self.features(x, None)?;
            self.predict_candidates_from_features(feats, x.dims()[0], nms)
        })
    }

    /// Candidate-first prediction reading a pre-packed `[b, h, w]` `u32` `[R, G, B, 0]` canvas directly into the
    /// int8 `u8` stem using an already-validated [`super::quant::Int8Plan`] (zero `f32` image materialisation).
    pub(crate) fn predict_candidates_rgb0_u8_with_plan(
        &self,
        plan: &super::quant::Int8Plan,
        rgb0: &[u32],
        b: usize,
        h: usize,
        w: usize,
        nms: &NmsConfig,
    ) -> Result<Vec<ImageCandidates>> {
        if !self.candidates_first_applies(Device::Cpu, nms) {
            return Err(folo_nn::Error::Invalid(
                "FoloModel::predict_candidates needs a fused model in eval mode (F32 on the CPU), single-label"
                    .into(),
            ));
        }
        folo_core::cpu::in_pool(|| {
            let _g = no_grad();
            self.check_hw(b, h, w)?;
            let feats = super::quant::exec::features_rgb0_u8(self, plan, rgb0, b, h, w)?;
            self.predict_candidates_from_features(feats, b, nms)
        })
    }

    fn predict_candidates_from_features(
        &self,
        feats: [Tensor; 3],
        b: usize,
        nms: &NmsConfig,
    ) -> Result<Vec<ImageCandidates>> {
        let levels = match (self.head_mode, &self.head.o2o) {
            (HeadMode::O2o, Some(o2o)) => o2o,
            _ => &self.head.levels,
        };
        predict_candidates_cpu_levels(
            &feats,
            b,
            self.head_mode,
            nms,
            self.config.dfl_margin,
            |l, x, conf| {
                let (b, _, h, w) = x.dims4()?;
                let cls = levels[l].cls_branch.forward(x)?;
                extract_cls_candidates(&cls, b, h * w, self.head.num_classes, conf)
            },
            |l, x, need, offset, wants, want_strides| {
                self.boxes_at(&levels[l], x, need, offset, wants, want_strides)
            },
        )
    }

    /// The single-label post-process of one image's candidates from [`FoloModel::predict_candidates`] for the
    /// [`FoloModel::head_mode`] branch: class-aware NMS (§9.3, with the box fusion `nms.fusion`, §9.4) for
    /// `o2m`, §6.6's top-k for `o2o`. Highest score first, in network-input pixels. `c` must come from
    /// [`FoloModel::predict_candidates`] with the same `nms` (DFL fusion needs its precisions).
    pub fn finish_candidates(&self, c: &ImageCandidates, nms: &NmsConfig) -> Vec<Detection> {
        c.finish(self.head_mode, nms)
    }

    /// Which DFL side statistics `nms` needs on this model's branch (`o2m` only).
    pub(super) fn dfl_wants(&self, nms: &NmsConfig) -> DflWants {
        DflWants::for_mode(self.head_mode, nms)
    }

    /// Whether the post-process of `nms` needs each candidate's anchor stride (`o2m` head).
    pub(super) fn wants_strides(&self, nms: &NmsConfig) -> bool {
        DflWants::wants_strides(self.head_mode, nms)
    }

    /// One level's box branch at the anchors `need[img]` (local, ascending) of `x` (`[B, C, h, w]`), decoded into
    /// per-image candidate records (global anchors from `offset`), plus any requested DFL statistics and strides.
    #[allow(clippy::too_many_arguments)]
    fn boxes_at(
        &self,
        level: &HeadLevel,
        x: &Tensor,
        need: &[Vec<Found>],
        offset: usize,
        wants: DflWants,
        want_strides: bool,
    ) -> Result<Vec<ImageCandidates>> {
        let bx = &level.box_branch;
        let c1 = bx.conv1.conv.config();
        let conv1_3x3 =
            (c1.kernel == 3 && c1.stride == 1 && c1.padding == 1 && c1.dilation == 1 && c1.groups == 1)
                .then_some((c1.in_channels, c1.out_channels));
        run_box_branch_at(
            x,
            need,
            self.head.reg_max,
            level.stride,
            offset,
            wants,
            want_strides,
            conv1_3x3,
            || bx.forward(x),
            |sites, field| {
                let h0 = conv_at(&bx.conv0, x, field)?;
                let h1 = conv_at(&bx.conv1, &h0, sites)?;
                drop(h0);
                let p = bx.out.config().params();
                Ok(h1.conv2d_act_at(&bx.out.weight, bx.out.bias.as_ref(), &p, None, sites)?)
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ModelConfig;
    use folo_core::rng::Rng;

    /// The box branch at isolated anchors (every corner, every border, even and odd coordinates, neighbours
    /// across a Winograd tile edge) of a rectangular input whose P5 map has odd sides, in two images with
    /// different anchors: the dense forward's boxes bit for bit, with every buffer the branch did not write
    /// poisoned to NaN.
    #[test]
    fn isolated_sites_get_the_dense_boxes() {
        folo_core::cpu::poison_uninit(true);
        let mut m = FoloModel::with_rng(ModelConfig::new("n", 3).unwrap(), &mut Rng::seed(21)).unwrap();
        m.fuse().unwrap();
        let x = Tensor::rand_uniform([2, 3, 352, 160], 0.0, 1.0, &mut Rng::seed(22));
        let _g = no_grad();
        let out = m.forward(&x).unwrap();
        let dense: Vec<Vec<crate::boxes::Xyxy>> =
            out.decode_images().unwrap().into_iter().map(|d| d.0).collect();
        let feats = m.features(&x, None).unwrap();
        for (l, lv) in out.anchors.levels.iter().enumerate() {
            let (h, w) = (lv.height, lv.width);
            let first =
                [(0, 0), (0, w - 1), (h - 1, 0), (h - 1, w - 1), (0, w / 2), (h / 2, 0), (h - 1, w / 2)];
            let second =
                [(h / 2, w - 1), (1, 1), (2, 3), (3, 2), (h - 2, w - 2), (h / 2, w / 2), (h / 2 + 1, w / 2)];
            let need: Vec<Vec<Found>> = [&first[..], &second[..]]
                .iter()
                .map(|pts| {
                    let mut v: Vec<u32> = pts.iter().map(|&(y, x)| (y * w + x) as u32).collect();
                    v.sort_unstable();
                    v.dedup();
                    v.into_iter().map(|j| (j, 0, 1.0)).collect()
                })
                .collect();
            let got = m
                .boxes_at(&m.head.levels[l], &feats[l], &need, lv.start, DflWants::default(), false)
                .unwrap();
            for (i, (g, n)) in got.iter().zip(&need).enumerate() {
                assert_eq!(g.cands.len(), n.len());
                assert_eq!(g.precisions, None);
                assert_eq!(g.entropies, None);
                assert_eq!(g.strides, None);
                for c in &g.cands {
                    let want = dense[i][c.anchor as usize];
                    let bits = |b: &crate::boxes::Xyxy| [b.x1, b.y1, b.x2, b.y2].map(f32::to_bits);
                    assert_eq!(bits(&c.bbox), bits(&want), "level {l}, image {i}, anchor {}", c.anchor);
                }
            }
        }
    }

    /// Mixed Winograd/direct dispatch (`conv0` on direct `8->64` or F(2×2) `16->64` at `40×40`, `conv1` on
    /// F(4×4) `64->64` at `40×40`) under `poison_uninit(true)`: `boxes_at` populates the full 6×6 patch of each
    /// requested 4×4 tile in `conv0`, so `conv1` never reads NaN and matches the dense forward bit for bit.
    #[test]
    fn mixed_f2_conv0_f4_conv1_sites_match_dense_under_poison() {
        use crate::model::blocks::Init;

        folo_core::cpu::poison_uninit(true);
        let mut rng = Rng::seed(31);
        let mut m = FoloModel::with_rng(ModelConfig::new("n", 3).unwrap(), &mut rng).unwrap();
        m.fuse().unwrap();
        let anchors = m.anchors(320, 320);
        let lv = &anchors.levels[0]; // P3: 40×40
        let (h, w) = (lv.height, lv.width);
        assert_eq!((h, w), (40, 40));
        assert_eq!(m.head.levels[0].box_branch.conv1.conv.config().in_channels, 64);
        assert_eq!(m.head.levels[0].box_branch.conv1.conv.config().out_channels, 64);
        // Isolated sites covering tile corners, tile interior, borders and adjacent tile boundaries.
        let pts = [(0, 0), (4, 4), (5, 5), (7, 7), (16, 20), (23, 19), (39, 39)];
        let need: Vec<Vec<Found>> = vec![pts.iter().map(|&(y, x)| ((y * w + x) as u32, 0, 1.0)).collect()];
        let _g = no_grad();
        let (hw, rm) = (h * w, m.head.reg_max);
        // `c_in = 8` puts `conv0` on direct conv; `c_in = 16` puts `conv0` on F(2×2) (`16*64 < 2048`,
        // `tiles = 100 < 200`); in both cases `conv1` (`64->64` at `40×40`) runs F(4×4).
        for c_in in [8usize, 16] {
            let mut conv0 = Init::new(&mut rng).conv(c_in, 64, 3, 1);
            conv0.fuse_().unwrap();
            m.head.levels[0].box_branch.conv0 = conv0;
            let feat = Tensor::rand_uniform([1, c_in, h, w], -1.0, 1.0, &mut rng);
            let dense_raw = m.head.levels[0].box_branch.forward(&feat).unwrap();
            let got =
                m.boxes_at(&m.head.levels[0], &feat, &need, lv.start, DflWants::default(), false).unwrap();
            assert_eq!(got[0].cands.len(), pts.len());
            dense_raw
                .with_f32_slice(|rg| {
                    let mut bins = vec![0f32; rm];
                    for c in &got[0].cands {
                        let k = c.anchor as usize;
                        let j = k - lv.start;
                        let (want, _, _, _) = dfl_box(
                            &mut bins,
                            |r| rg[r * hw + j],
                            anchors.points[k],
                            anchors.strides[k],
                            DflWants::default(),
                        );
                        let bits = |b: &crate::boxes::Xyxy| [b.x1, b.y1, b.x2, b.y2].map(f32::to_bits);
                        assert_eq!(bits(&c.bbox), bits(&want), "c_in={c_in} -> F(4x4) anchor {k}");
                    }
                })
                .unwrap();
        }
    }

    /// Sparse candidate-first parity at P5 `20x20` (`640x640` input) under `poison_uninit(true)` when `conv1`
    /// takes Winograd F(4x4) (`128->128` has `C*O >= 8192`): `boxes_at` must populate full 6x6 tile patches
    /// in `conv0` so `conv1` never reads NaN and matches dense bit for bit.
    #[test]
    fn p5_20x20_f4_sites_match_dense_under_poison() {
        use crate::model::blocks::Init;

        folo_core::cpu::poison_uninit(true);
        let mut rng = Rng::seed(47);
        let mut m = FoloModel::with_rng(ModelConfig::new("n", 3).unwrap(), &mut rng).unwrap();
        let mut init = Init::new(&mut rng);
        let c_mid = 128;
        m.head.levels[2].box_branch.conv0 = init.conv(64, c_mid, 3, 1);
        m.head.levels[2].box_branch.conv1 = init.conv(c_mid, 64, 3, 1);
        m.fuse().unwrap();
        let anchors = m.anchors(640, 640);
        let lv = &anchors.levels[2]; // P5: 20x20
        let (h, w) = (lv.height, lv.width);
        assert_eq!((h, w), (20, 20));
        assert!(folo_core::cpu::uses_winograd4_3x3(c_mid, 64, h, w));
        let pts = [(0, 0), (3, 3), (4, 4), (7, 8), (11, 12), (16, 16), (19, 19)];
        let need: Vec<Vec<Found>> = vec![pts.iter().map(|&(y, x)| ((y * w + x) as u32, 0, 1.0)).collect()];
        assert!(build_sparse_sites_and_field(&need, 1, h, w, 4).unwrap().is_some());
        let _g = no_grad();
        let feat = Tensor::rand_uniform([1, 64, h, w], -1.0, 1.0, &mut rng);
        let dense_raw = m.head.levels[2].box_branch.forward(&feat).unwrap();
        let got = m.boxes_at(&m.head.levels[2], &feat, &need, lv.start, DflWants::default(), false).unwrap();
        assert_eq!(got[0].cands.len(), pts.len());
        let (hw, rm) = (h * w, m.head.reg_max);
        dense_raw
            .with_f32_slice(|rg| {
                let mut bins = vec![0f32; rm];
                for c in &got[0].cands {
                    let k = c.anchor as usize;
                    let j = k - lv.start;
                    let (want, _, _, _) = dfl_box(
                        &mut bins,
                        |r| rg[r * hw + j],
                        anchors.points[k],
                        anchors.strides[k],
                        DflWants::default(),
                    );
                    let bits = |b: &crate::boxes::Xyxy| [b.x1, b.y1, b.x2, b.y2].map(f32::to_bits);
                    assert_eq!(bits(&c.bbox), bits(&want), "P5 20x20 F(4x4) anchor {k}");
                }
            })
            .unwrap();
    }
}

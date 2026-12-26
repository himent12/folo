//! Candidate-first prediction (docs/MODEL.md §9.5): the head's class branches run densely, the candidates are
//! read straight from each level's class map, and the box branch runs only where a candidate needs a box.
//!
//! The box branch (`conv0`, `conv1`: 3×3, `out`: 1×1) and the class branch are independent functions of the same
//! level feature, so the class scores, and with them the candidate set, are the dense forward's. A candidate's
//! box needs `out` at its own pixel, `conv1` at that pixel and `conv0` on the input patch `conv1` reads (that
//! pixel's 3×3 receptive field, or the full 6×6 patch of its 4×4 tile when `conv1` may take Winograd F(4×4)). The
//! 3×3 convs run through [`Tensor::conv2d_act_at_tiles`]. The 1×1 projection uses the dense conv's arithmetic
//! on the selected columns, keeping small projections compact through DFL decode. Every value a candidate reads
//! is then the dense forward's, and every box is the dense path's bit for bit.

use folo_core::{DType, Device, Tensor, with_no_grad};
use folo_nn::{Conv2d, Conv2dConfig, ConvBnAct, Forward, Module, Result};
use rayon::prelude::*;

use super::FoloModel;
use super::attn_simd::{is_cpu_f32, with_stack_or_heap};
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
        self.finish_with_iou_logits(mode, nms, None)
    }

    pub(crate) fn finish_with_iou_logits(
        &self,
        mode: HeadMode,
        nms: &NmsConfig,
        iou_logits: Option<&[f32]>,
    ) -> Vec<Detection> {
        let dfl = DflInputs {
            precision: self.precisions.as_deref(),
            bin_precision: self.bin_precisions.as_deref(),
            entropy: self.entropies.as_deref(),
            strides: self.strides.as_deref(),
            iou_logits,
        };
        finish_candidates(mode, &self.cands, dfl, nms)
    }

    /// The levels all carry the same requested fields, including for empty images.
    /// Keep their anchor order and move each image's first nonempty buffers into the result.
    pub(crate) fn merge_levels(boxed: Vec<Vec<ImageCandidates>>, margin: u32) -> Vec<ImageCandidates> {
        let mut levels = boxed.into_iter();
        let mut out = levels.next().unwrap_or_default();
        for level in levels {
            debug_assert_eq!(level.len(), out.len());
            for (dst, src) in out.iter_mut().zip(level) {
                if dst.cands.is_empty() {
                    *dst = src;
                } else {
                    dst.extend_from(src);
                }
            }
        }
        if margin != 0 {
            for img in &mut out {
                for c in &mut img.cands {
                    c.bbox = c.bbox.remove_dfl_margin(margin);
                }
            }
        }
        out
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
    // Only o2o needs a global top-k. On o2m start the box branch as soon as its
    // level's scores are ready, without transposing candidate lists between stages.
    if mode == HeadMode::O2m {
        let boxed = (0..3)
            .into_par_iter()
            .map(|l| {
                with_no_grad(|| {
                    let mut found = class_level(l, &feats[l], cand_conf)?;
                    for img in &mut found {
                        filter_o2m(img, nms);
                    }
                    box_level(l, &feats[l], &found, offsets[l], wants, want_strides)
                })
            })
            .collect::<Result<_>>()?;
        return Ok(ImageCandidates::merge_levels(boxed, margin));
    }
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
    Ok(ImageCandidates::merge_levels(boxed, margin))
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

/// Project the selected pixels as one `[1, C, 1, sites]` image, in the same order as `need`.
/// The 1×1 GEMM and its bias epilogue are unchanged. A column's position affects neither.
fn compact_box_logits(
    h1: &Tensor,
    out: &Conv2d,
    need: &[Vec<Found>],
    sites: usize,
    [h, w]: [usize; 2],
    channels: usize,
) -> Result<Option<Tensor>> {
    let cfg = *out.config();
    let c = cfg.in_channels;
    // Bound K to one KC block and keep the combined batch below the GEMM parallel
    // threshold (2 * C * channels * sites < 2^21). C >= 16 also bounds the output
    // below the parallel poison-fill threshold of 2^16 floats. Combining small calls
    // must not introduce a Rayon join while the convolution borrows its weights.
    if folo_core::is_grad_enabled()
        || !(16..=256).contains(&c)
        || channels == 0
        || h == 0
        || w == 0
        || sites == 0
        || sites.saturating_mul(c).saturating_mul(channels) >= 1 << 20
        || cfg != Conv2dConfig::new(c, channels, 1).bias(cfg.bias)
        || !is_cpu_f32(h1, &[need.len(), c, h, w])
        || !h1.is_contiguous()
        || !is_cpu_f32(&out.weight, &[channels, c, 1, 1])
        || !out.weight.is_contiguous()
        || out.bias.as_ref().is_some_and(|b| !is_cpu_f32(b, &[channels]) || !b.is_contiguous())
    {
        return Ok(None);
    }
    let hw = h * w;
    let mut cols = folo_core::cpu::take_buffer(c * sites);
    h1.with_f32_slice(|x| {
        let mut start = 0;
        for (img, v) in x.chunks_exact(c * hw).zip(need) {
            if v.is_empty() {
                continue;
            }
            for (row, plane) in cols.chunks_exact_mut(sites).zip(img.chunks_exact(hw)) {
                for (d, &(j, _, _)) in row[start..].iter_mut().zip(v) {
                    *d = plane[j as usize];
                }
            }
            start += v.len();
        }
        debug_assert_eq!(start, sites);
    })?;
    let x = Tensor::from_vec(cols, [1, c, 1, sites])?;
    Ok(Some(x.conv2d_act(&out.weight, out.bias.as_ref(), &cfg.params(), None)?))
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
    out: &Conv2d,
    run_dense: impl FnOnce() -> Result<Tensor>,
    run_hidden: impl FnOnce(&Tensor, &Tensor) -> Result<Tensor>,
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
    let (raw, compact_cols) = match build_sparse_sites_and_field(need, b, h, w, tile)? {
        Some((sites, field)) => {
            let h1 = run_hidden(&sites, &field)?;
            let n = sites.numel();
            if let Some(y) = compact_box_logits(&h1, out, need, n, [h, w], 4 * rm)? {
                (y, Some(n))
            } else {
                let p = out.config().params();
                (h1.conv2d_act_at(&out.weight, out.bias.as_ref(), &p, None, &sites)?, None)
            }
        }
        None => (run_dense()?, None),
    };
    let cols = compact_cols.unwrap_or(hw);
    Ok(raw.with_f32_slice(|rg| {
        // A compact batch shares each channel row. A full map starts new rows for each image.
        let mut base = 0;
        need.iter()
            .map(|v| {
                let rg = &rg[base..];
                base += if compact_cols.is_some() { v.len() } else { 4 * rm * hw };
                with_stack_or_heap::<f32, 16, _>(rm, 0.0, |bins| {
                    let mut out = ImageCandidates::with_capacity(v.len(), wants, want_strides);
                    for (i, &(j, class, score)) in v.iter().enumerate() {
                        let (j, k) = (j as usize, offset + j as usize);
                        let point = [(j % w) as f32 + 0.5, (j / w) as f32 + 0.5];
                        let col = if compact_cols.is_some() { i } else { j };
                        let (bbox, p, bp, ent) = dfl_box(bins, |r| rg[r * cols + col], point, st, wants);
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
    if a != 0 && a <= CPU_DECODE_BLOCK {
        let mut found = Vec::new();
        single_label_block(cl, a, 0, a, conf, &mut found);
        return found;
    }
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

fn filter_o2m(img: &mut Vec<Found>, nms: &NmsConfig) {
    img.retain(|f| nms.score_passes(f.2, nms.candidate_conf_for_class(f.1)) && class_allowed(nms, f.1));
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
        HeadMode::O2m => found.map(|mut v| {
            filter_o2m(&mut v, nms);
            v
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

    /// Select and decode candidates from the three feature pyramid levels.
    pub(super) fn predict_candidates_from_features(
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
            &bx.out,
            || bx.forward(x),
            |sites, field| {
                let h0 = conv_at(&bx.conv0, x, field)?;
                conv_at(&bx.conv1, &h0, sites)
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::ModelConfig;
    use folo_core::no_grad;
    use folo_core::rng::Rng;

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn compact_projection_does_not_join_rayon_under_weight_guard() -> Result<()> {
        let mut rng = Rng::seed(53);
        let out = Conv2d::new(Conv2dConfig::new(64, 64, 1), &mut rng);
        let x = Tensor::zeros([2, 64, 16, 16]);
        let mut need = vec![(0..128).map(|j| (j, 0, 0.5)).collect::<Vec<_>>(); 2];
        need[1].pop(); // 255 sites: maximum serial GEMM batch for 64->64.
        let writer = out.weight.clone();
        #[allow(deprecated)]
        let pool = rayon::ThreadPoolBuilder::new().num_threads(1).breadth_first().build().unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        pool.spawn(move || {
            let _g = no_grad();
            let (res, ()) = rayon::join(
                || compact_box_logits(&x, &out, &need, 255, [16, 16], 64).unwrap(),
                || writer.update_f32(|v| v.fill(0.)).unwrap(),
            );
            tx.send(res).unwrap();
        });
        let res = rx.recv_timeout(std::time::Duration::from_secs(10)).expect("blocked weight writer");
        assert_eq!(res.expect("compact projection").dims(), [1, 64, 1, 255]);
        Ok(())
    }

    #[test]
    fn compact_projection_keeps_parallel_batches_on_the_site_kernel() -> Result<()> {
        let _g = no_grad();
        let out = Conv2d::new(Conv2dConfig::new(64, 64, 1), &mut Rng::seed(51));
        let x = Tensor::zeros([2, 64, 16, 16]);
        let mut need = vec![(0..128).map(|j| (j, 0, 0.5)).collect::<Vec<_>>(); 2];
        // Each image is a serial GEMM, but 256 columns together would join the pool.
        assert!(compact_box_logits(&x, &out, &need, 256, [16, 16], 64)?.is_none());
        need[1].pop();
        assert!(compact_box_logits(&x, &out, &need, 255, [16, 16], 64)?.is_some());
        assert!(compact_box_logits(&x, &out, &need, 0, [16, 16], 64)?.is_none());
        assert!(compact_box_logits(&x, &out, &need, 1, [0, 16], 64)?.is_none());
        assert!(compact_box_logits(&x, &out, &need, 1, [16, 16], 0)?.is_none());
        Ok(())
    }

    #[test]
    fn compact_projection_preserves_ragged_batches_and_dfl_stats() -> Result<()> {
        let _g = no_grad();
        let mut rng = Rng::seed(512);
        let (h, w) = (6, 11);
        // Equal scores, repeated local anchors in different images and a partial GEMM panel.
        let need = [
            vec![],
            vec![(0, 1, 0.75), (65, 0, 0.75)],
            vec![],
            (0..17).map(|j| (j * 4, j % 3, 0.75)).collect(),
            vec![],
        ];
        let n = need.iter().map(Vec::len).sum();
        for (c, rm, bias) in [(64, 16, true), (32, 7, false), (16, 4, true)] {
            let out = Conv2d::new(Conv2dConfig::new(c, 4 * rm, 1).bias(bias), &mut rng);
            let padded = Tensor::rand_uniform([need.len(), c, h, w + 1], -1., 1., &mut rng);
            let strided = padded.narrow(3, 1, w)?;
            let x = strided.contiguous()?;
            let project = |t| compact_box_logits(t, &out, &need, n, [h, w], 4 * rm);
            let logits = project(&x)?.expect("small contiguous projection");
            assert_eq!(logits.dims(), [1, 4 * rm, 1, n]);
            let values = logits.to_vec::<f32>()?;
            let dense = out.forward(&x)?.to_vec::<f32>()?;
            let mut col = 0;
            for (img, v) in need.iter().enumerate() {
                for &(j, _, _) in v {
                    for r in 0..4 * rm {
                        let expected = dense[(img * 4 * rm + r) * h * w + j as usize];
                        assert_eq!(values[r * n + col].to_bits(), expected.to_bits());
                    }
                    col += 1;
                }
            }
            // Force the original map path on identical features, including empty images.
            assert!(project(&strided)?.is_none());
            let decode = |features: &Tensor| {
                run_box_branch_at(
                    &x,
                    &need,
                    rm,
                    16,
                    113,
                    DflWants { side: true, bin: true, ent: true },
                    true,
                    None,
                    &out,
                    || panic!("sparse field expected"),
                    |_, _| Ok(features.clone()),
                )
            };
            assert_eq!(decode(&x)?, decode(&strided)?);
        }
        Ok(())
    }

    #[test]
    fn single_label_keeps_first_sigmoid_winner_and_nan_rules() {
        let a = CPU_DECODE_BLOCK + 7;
        let mut cl = vec![-10.; 3 * a];
        for (j, logits) in [
            [f32::NAN, 4., 9.],
            [0., f32::NAN, 3.],
            [-0., 0., -0.],
            [-1., 2., 2.],
            [20., 30., f32::INFINITY],
            [f32::NEG_INFINITY, f32::NAN, 0.],
            [2., 4., 3.],
        ]
        .iter()
        .enumerate()
        {
            for (c, &v) in logits.iter().enumerate() {
                cl[c * a + j] = v;
                cl[c * a + CPU_DECODE_BLOCK + j] = v;
            }
        }
        for conf in [-1., 0., 0.49, 0.5, 0.9, 1.] {
            let expected: Vec<_> = (0..a)
                .filter_map(|j| {
                    let score = |c: usize| crate::decode::sigmoid(cl[c * a + j]);
                    let best = (1..3).fold(0, |best, c| if score(c) > score(best) { c } else { best });
                    (score(best) > conf).then(|| (j as u32, best as u32, score(best)))
                })
                .collect();
            assert_eq!(level_candidates(&cl, a, conf), expected);
        }
    }

    #[test]
    fn merging_sparse_levels_keeps_per_image_side_data_in_anchor_order() {
        let wants = DflWants { side: true, bin: true, ent: true };
        let empty = || ImageCandidates::empty(wants, true);
        let bbox = crate::boxes::Xyxy::new(0., 0., 9., 20.);
        let at = |anchor: u32| {
            let mut img = empty();
            let v = anchor as f32;
            img.push_cand(
                Candidate { anchor, bbox, class: 0, score: 0.9 },
                Some([v; 4]),
                Some([v + 1.; 4]),
                Some(v + 2.),
                v + 3.,
            );
            img
        };
        let levels =
            vec![vec![empty(), at(1), empty()], vec![at(8), empty(), empty()], vec![at(12), at(13), empty()]];
        let mut want = vec![at(8), at(1), empty()];
        want[0].extend_from(at(12));
        want[1].extend_from(at(13));
        assert_eq!(ImageCandidates::merge_levels(levels.clone(), 0), want);
        for c in want.iter_mut().flat_map(|img| &mut img.cands) {
            c.bbox = bbox.remove_dfl_margin(2);
        }
        assert_eq!(ImageCandidates::merge_levels(levels, 2), want);
    }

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

    #[track_caller]
    fn check_sites_match_dense(
        m: &FoloModel,
        level: usize,
        feat: &Tensor,
        anchors: &crate::decode::Anchors,
        pts: &[(usize, usize)],
        label: &str,
    ) {
        let lv = &anchors.levels[level];
        let need: Vec<Vec<Found>> =
            vec![pts.iter().map(|&(y, x)| ((y * lv.width + x) as u32, 0, 1.0)).collect()];
        let dense_raw = m.head.levels[level].box_branch.forward(feat).unwrap();
        let got =
            m.boxes_at(&m.head.levels[level], feat, &need, lv.start, DflWants::default(), false).unwrap();
        assert_eq!(got[0].cands.len(), pts.len());
        let bits = |b: &crate::boxes::Xyxy| [b.x1, b.y1, b.x2, b.y2].map(f32::to_bits);
        let (hw, rm) = (lv.height * lv.width, m.head.reg_max);
        dense_raw
            .with_f32_slice(|rg| {
                let mut bins = vec![0f32; rm];
                for c in &got[0].cands {
                    let k = c.anchor as usize;
                    let (want, _, _, _) = dfl_box(
                        &mut bins,
                        |r| rg[r * hw + (k - lv.start)],
                        anchors.points[k],
                        anchors.strides[k],
                        DflWants::default(),
                    );
                    assert_eq!(bits(&c.bbox), bits(&want), "{label} anchor {k}");
                }
            })
            .unwrap();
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
        let (h, w) = (anchors.levels[0].height, anchors.levels[0].width);
        assert_eq!((h, w), (40, 40));
        assert_eq!(m.head.levels[0].box_branch.conv1.conv.config().in_channels, 64);
        assert_eq!(m.head.levels[0].box_branch.conv1.conv.config().out_channels, 64);
        // Isolated sites covering tile corners, tile interior, borders and adjacent tile boundaries.
        let pts = [(0, 0), (4, 4), (5, 5), (7, 7), (16, 20), (23, 19), (39, 39)];
        let _g = no_grad();
        // `c_in = 8` puts `conv0` on direct conv; `c_in = 16` puts `conv0` on F(2×2) (`16*64 < 2048`,
        // `tiles = 100 < 200`); in both cases `conv1` (`64->64` at `40×40`) runs F(4×4).
        for c_in in [8usize, 16] {
            let mut conv0 = Init::new(&mut rng).conv(c_in, 64, 3, 1);
            conv0.fuse_().unwrap();
            m.head.levels[0].box_branch.conv0 = conv0;
            let feat = Tensor::rand_uniform([1, c_in, h, w], -1.0, 1.0, &mut rng);
            check_sites_match_dense(&m, 0, &feat, &anchors, &pts, &format!("c_in={c_in} -> F(4x4)"));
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
        let (h, w) = (anchors.levels[2].height, anchors.levels[2].width);
        assert_eq!((h, w), (20, 20));
        assert!(folo_core::cpu::uses_winograd4_3x3(c_mid, 64, h, w));
        let pts = [(0, 0), (3, 3), (4, 4), (7, 8), (11, 12), (16, 16), (19, 19)];
        let need: Vec<Vec<Found>> = vec![pts.iter().map(|&(y, x)| ((y * w + x) as u32, 0, 1.0)).collect()];
        assert!(build_sparse_sites_and_field(&need, 1, h, w, 4).unwrap().is_some());
        let _g = no_grad();
        let feat = Tensor::rand_uniform([1, 64, h, w], -1.0, 1.0, &mut rng);
        check_sites_match_dense(&m, 2, &feat, &anchors, &pts, "P5 20x20 F(4x4)");
    }
}

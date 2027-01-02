//! Opt-in Top-K Sparse Multi-Scale Box-Edge + Geometry-Biased Cross-Object Query Refiner
//! ([`SparseQueryRefiner`], `head.sparse.*`).
//!
//! Runs after the dense `LazyAlignHead` (and optional `LoopedFdrHead`) strictly on the top-`K`
//! candidate proposals per image (`K ∈ 16..=512`, e.g. `300`, clamped to `A` on small images):
//! 1. Compresses `[P3, P4, P5]` via `1×1` convolutions (`proj_p3/p4/p5: C_l → d_s`, `d_s = d_q / 4`).
//! 2. Selects top-`K` anchor indices per image by `max_c cls_raw` (non-blocking, detached indices) and
//!    differentiably DFL-decodes their boxes `(x1, y1, x2, y2)` in input-pixel coordinates.
//! 3. Samples all 3 pyramid levels bilinearly at 9 canonical box points (4 corners, 4 edge midpoints,
//!    center), concatenates the `27·d_s` multi-scale edge features with a 7-D box geometry embedding
//!    `[cx/W, cy/H, w/W, h/H, log(w/h), max_cls_logit, iou_logit]`, and projects to `[B, K, d_q]`.
//! 4. Applies `L` (`0..=4`) Geometry-Biased Multi-Head Self-Attention + 2× SiLU FFN decoder layers
//!    ([`SparseRefineLayer`]) with pairwise 5-D box relation bias and zero-init LayerScale residuals.
//! 5. Predicts zero-initialized residual logits (`Δbox`, `Δcls`, optional `Δiou`) and scatters them back
//!    into `(box_raw, cls_raw, iou_raw)` via `scatter_add`, guaranteeing exact step-0 identity and seamless
//!    compatibility with the entire existing loss, GO-LSD, predictor, validator, and post-processing stack.

mod cdn;
mod layer;
mod sample;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_cdn;
#[cfg(test)]
mod tests_cdn_staging;
#[cfg(test)]
mod tests_cdn_train;
#[cfg(test)]
mod tests_edge;
#[cfg(test)]
mod tests_gpu;
#[cfg(test)]
mod tests_iter;

use std::sync::RwLock;

use folo_core::{DType, Device, Tensor};
use folo_nn::{
    Conv2d, Conv2dConfig, Error, Forward, LayerNorm, Linear, Module, ModuleList, Result, TensorKind,
};

use super::{cast_if_no_autocast, to_dtype_if_needed, to_f32};
use crate::model::blocks::{Fuse, Init};
use crate::model::init::LayerInit;
use layer::{layer_norm_f32, lin_f32};
use sample::{
    box_geometry_embedding, build_anchor_table, canonical_9pt_coords, decode_topk_boxes, sample_9pt_level,
};

pub use cdn::{
    CDN_ATTN_MASK_VALUE, CdnConfig, DEFAULT_CDN_BOX_NOISE_SCALE, DEFAULT_CDN_CLS_NOISE_PROB,
    DEFAULT_SPARSE_CDN_GROUPS, SPARSE_CDN_MAX_GROUPS, SPARSE_CDN_MAX_QUERIES, SparseCdnInput,
    SparseRefineOutput, SparseTrainContext, SparseTrainOutputs, sparse_cdn_seed,
};
pub use layer::SparseRefineLayer;

/// Minimum enabled top-K proposal count (`0` disables `SparseQueryRefiner`).
pub const SPARSE_REFINE_MIN_K: usize = 16;
/// Maximum enabled top-K proposal count.
pub const SPARSE_REFINE_MAX_K: usize = 512;
/// Maximum number of geometry-biased decoder layers.
pub const SPARSE_REFINE_MAX_LAYERS: usize = 4;

const ANCHOR_CACHE_CAPACITY: usize = 16;

type AnchorCacheKey = (Device, [(usize, usize); 3]);
type AnchorCacheEntry = (AnchorCacheKey, Tensor);

/// Scale-proportional hidden query dimension `d_q` (multiple of 16, divisible by 32):
/// `64` (`n`), `96` (`s`), `128` (`m`), `192` (`l` / `x`).
pub fn default_sparse_dim(scale: &str) -> usize {
    match scale {
        "n" => 64,
        "s" => 96,
        "m" => 128,
        "l" | "x" => 192,
        _ => 64,
    }
}

/// Default attention head count for query hidden dimension `d_q`: `(d_q / 32).max(2)`.
pub fn default_sparse_heads(d_q: usize) -> usize {
    (d_q / 32).max(2)
}

fn conv_f32(conv: &Conv2d, x: &Tensor) -> Result<Tensor> {
    let y = conv.forward(&cast_if_no_autocast(x, conv.weight.dtype())?)?;
    Ok(to_f32(y)?)
}

fn promote_lru(cache: &mut Vec<AnchorCacheEntry>, key: AnchorCacheKey) -> Option<Tensor> {
    let pos = cache.iter().rposition(|(k, _)| *k == key)?;
    let entry = cache.remove(pos);
    let existing = entry.1.clone();
    cache.push(entry);
    Some(existing)
}

/// Top-K Sparse Multi-Scale Box-Edge + Geometry-Biased Cross-Object Query Refiner (`head.sparse.*`).
///
/// Tensor / child names: `proj_p3`, `proj_p4`, `proj_p5`, `query_proj`, `layer0..layer{L-1}`,
/// optional `iter_gamma0..iter_gamma{L-2}` (when `iterative`), `out_norm`, `delta_box`, `delta_cls`,
/// optional `delta_iou`.
pub struct SparseQueryRefiner {
    /// P3 feature compression `Conv2d(C_P3 → d_s, 1×1, bias=true)`.
    pub proj_p3: Conv2d,
    /// P4 feature compression `Conv2d(C_P4 → d_s, 1×1, bias=true)`.
    pub proj_p4: Conv2d,
    /// P5 feature compression `Conv2d(C_P5 → d_s, 1×1, bias=true)`.
    pub proj_p5: Conv2d,
    /// Multi-scale 9-point feature + 7-D box geometry projection `Linear(27·d_s + 7 → d_q)`.
    pub query_proj: Linear,
    /// Stack of `L` geometry-biased self-attention + FFN decoder layers (`layer0..layer{L-1}`).
    pub layers: ModuleList<SparseRefineLayer>,
    /// Zero-initialized per-transition 1-D LayerScale gates (`iter_gamma0..iter_gamma{L-2}`, `[d_q]`,
    /// `StandardGroups::bn`, no WD/Muon) injecting refreshed 9-point features between intermediate
    /// decoder layers when `iterative` is enabled (empty when `!iterative`).
    iter_gammas: Vec<Tensor>,
    /// Final Pre-LN normalization `LayerNorm(d_q)` before zero-init residual output heads.
    pub out_norm: LayerNorm,
    /// Zero-initialized residual DFL box logit head `Linear(d_q → 4·reg_max)`.
    pub delta_box: Linear,
    /// Zero-initialized residual classification logit head `Linear(d_q → num_classes)`.
    pub delta_cls: Linear,
    /// Optional zero-initialized residual IoU quality logit head `Linear(d_q → 1)`.
    pub delta_iou: Option<Linear>,
    /// Whether to predict intermediate box deltas and re-sample `[P3, P4, P5]` + pairwise geometry
    /// after each intermediate decoder layer `l < L - 1`.
    iterative: bool,
    /// Neck input channel widths `[C_P3, C_P4, C_P5]`.
    pub in_channels: [usize; 3],
    /// Detection head strides `[8, 16, 32]`.
    pub strides: [u32; 3],
    /// Top-K candidate count per image (`16..=512`, clamped to `A` on small images).
    pub k: usize,
    /// Query hidden dimension `d_q` (multiple of 16).
    pub d_q: usize,
    /// Per-scale compressed feature width `d_s = d_q / 4`.
    pub d_s: usize,
    /// Number of attention heads in each [`SparseRefineLayer`].
    pub heads: usize,
    /// DFL bins per box side.
    pub reg_max: usize,
    /// Pixels subtracted from each decoded box side (`0..=4`, matching `FoloV2Config::dfl_margin`).
    pub dfl_margin: u32,
    /// Number of detection classes.
    pub num_classes: usize,
    /// Cached `[1, 1, reg_max, 1]` DFL bin ramp `[0, 1, ..., reg_max - 1]` on the active device.
    bins_cache: RwLock<Tensor>,
    /// Bounded LRU cache of `[3, A]` anchor coordinate tables `(ax_px, ay_px, stride_px)` per `(Device, level_hw)`.
    anchor_cache: RwLock<Vec<AnchorCacheEntry>>,
}

impl SparseQueryRefiner {
    /// Construct a `SparseQueryRefiner` with zero-initialized residual output heads and LayerScale.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        in_channels: [usize; 3],
        strides: [u32; 3],
        k: usize,
        num_layers: usize,
        d_q: usize,
        heads: usize,
        reg_max: usize,
        num_classes: usize,
        has_iou_head: bool,
        init_ctx: &mut Init,
    ) -> Result<Self> {
        Self::build(
            in_channels,
            strides,
            k,
            num_layers,
            d_q,
            heads,
            reg_max,
            num_classes,
            has_iou_head,
            &mut init_ctx.layers(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn build(
        in_channels: [usize; 3],
        strides: [u32; 3],
        k: usize,
        num_layers: usize,
        d_q: usize,
        heads: usize,
        reg_max: usize,
        num_classes: usize,
        has_iou_head: bool,
        init_ctx: &mut LayerInit,
    ) -> Result<Self> {
        if !(SPARSE_REFINE_MIN_K..=SPARSE_REFINE_MAX_K).contains(&k) {
            return Err(Error::Invalid(format!(
                "SparseQueryRefiner: k ({k}) must be in {SPARSE_REFINE_MIN_K}..={SPARSE_REFINE_MAX_K}"
            )));
        }
        if num_layers > SPARSE_REFINE_MAX_LAYERS {
            return Err(Error::Invalid(format!(
                "SparseQueryRefiner: layers ({num_layers}) must be in 0..={SPARSE_REFINE_MAX_LAYERS}"
            )));
        }
        if d_q == 0 || !d_q.is_multiple_of(16) || heads == 0 || !d_q.is_multiple_of(heads) {
            return Err(Error::Invalid(format!(
                "SparseQueryRefiner: d_q ({d_q}) must be a positive multiple of 16 and divisible by heads ({heads})"
            )));
        }
        if reg_max < 2 || num_classes == 0 {
            return Err(Error::Invalid(format!(
                "SparseQueryRefiner: invalid reg_max={reg_max} or num_classes={num_classes}"
            )));
        }
        let d_s = d_q / 4;
        let q_in_dim = 3 * 9 * d_s + 7;
        let proj_p3 = init_ctx.conv2d(Conv2dConfig::new(in_channels[0], d_s, 1));
        let proj_p4 = init_ctx.conv2d(Conv2dConfig::new(in_channels[1], d_s, 1));
        let proj_p5 = init_ctx.conv2d(Conv2dConfig::new(in_channels[2], d_s, 1));
        let query_proj = init_ctx.linear(q_in_dim, d_q);
        let blocks = (0..num_layers)
            .map(|_| SparseRefineLayer::build(d_q, heads, init_ctx))
            .collect::<Result<Vec<_>>>()?;
        let out_norm = LayerNorm::new(d_q)?;
        let delta_box = init_ctx.zero_linear(d_q, 4 * reg_max)?;
        let delta_cls = init_ctx.zero_linear(d_q, num_classes)?;
        let delta_iou = has_iou_head.then(|| init_ctx.zero_linear(d_q, 1)).transpose()?;
        let bins_data: Vec<f32> = (0..reg_max).map(|r| r as f32).collect();
        let bins = Tensor::from_vec(bins_data, [1, 1, reg_max, 1])?;

        Ok(Self {
            proj_p3,
            proj_p4,
            proj_p5,
            query_proj,
            layers: ModuleList::with_prefix("layer", blocks),
            iter_gammas: Vec::new(),
            out_norm,
            delta_box,
            delta_cls,
            delta_iou,
            iterative: false,
            in_channels,
            strides,
            k,
            d_q,
            d_s,
            heads,
            reg_max,
            dfl_margin: 0,
            num_classes,
            bins_cache: RwLock::new(bins),
            anchor_cache: RwLock::new(Vec::new()),
        })
    }

    /// Set the signed DFL margin (`0..=4`) removed before box clamping, 9-point sampling, and pairwise IoU.
    pub fn with_dfl_margin(mut self, dfl_margin: u32) -> Self {
        self.dfl_margin = dfl_margin;
        self
    }

    /// Whether iterative per-layer multi-scale box re-sampling (`sparse_refine_iter`) is enabled.
    pub fn is_iterative(&self) -> bool {
        self.iterative
    }

    /// Per-transition 1-D LayerScale gates (`iter_gamma0..iter_gamma{L-2}`, empty when `!is_iterative()`).
    pub fn iter_gammas(&self) -> &[Tensor] {
        &self.iter_gammas
    }

    /// Enable or disable iterative per-layer multi-scale box re-sampling (`sparse_refine_iter`).
    ///
    /// Requires `layers.len() >= 2`. Allocates `L - 1` zero-initialized 1-D LayerScale gates
    /// (`iter_gamma0..iter_gamma{L-2}`, shape `[d_q]`, `F32` on `query_proj.weight.device()`,
    /// `StandardGroups::bn`) so step-0 is bit-exact identity without consuming any RNG state.
    /// Calling `with_iterative(true)` when iterative refinement is already enabled preserves any
    /// existing learned gate tensors.
    pub fn with_iterative(mut self, iterative: bool) -> Result<Self> {
        if iterative {
            if self.layers.len() < 2 {
                return Err(Error::Invalid(format!(
                    "SparseQueryRefiner: iterative refinement requires layers >= 2, got {}",
                    self.layers.len()
                )));
            }
            let want = self.layers.len() - 1;
            if !self.iterative || self.iter_gammas.len() != want {
                let dev = self.query_proj.weight.device();
                self.iter_gammas = (0..want)
                    .map(|_| Ok(Tensor::zeros_with([self.d_q], DType::F32, dev)?.requires_grad_()))
                    .collect::<Result<Vec<_>>>()?;
            }
            self.iterative = true;
        } else {
            self.iterative = false;
            self.iter_gammas.clear();
        }
        Ok(self)
    }

    /// Return the cached `[1, 1, reg_max, 1]` DFL bin ramp on `dev` in `F32`.
    pub(crate) fn bins_on(&self, dev: Device) -> Result<Tensor> {
        {
            let guard = self.bins_cache.read().expect("bins_cache poisoned");
            if guard.device() == dev {
                return Ok(guard.clone());
            }
        }
        let mut guard = self.bins_cache.write().expect("bins_cache poisoned");
        if guard.device() != dev {
            let _g = folo_core::no_grad();
            *guard = guard.to_device(dev)?;
        }
        Ok(guard.clone())
    }

    /// Return the cached `[3, A]` anchor table `(ax_px, ay_px, stride_px)` on `dev` in `F32`.
    pub(crate) fn cached_anchors(&self, dev: Device, level_hw: [(usize, usize); 3]) -> Result<Tensor> {
        let key = (dev, level_hw);
        let hit = {
            let cache = self.anchor_cache.read().expect("anchor_cache poisoned");
            cache
                .iter()
                .rposition(|(k, _)| *k == key)
                .map(|pos| (cache[pos].1.clone(), pos + 1 == cache.len()))
        };
        if let Some((tbl, is_mru)) = hit {
            return Ok(if is_mru {
                tbl
            } else {
                promote_lru(&mut self.anchor_cache.write().expect("anchor_cache poisoned"), key)
                    .unwrap_or(tbl)
            });
        }
        let tbl = {
            let _g = folo_core::no_grad();
            let total: usize = level_hw.iter().map(|&(h, w)| h * w).sum();
            let data = build_anchor_table(level_hw, self.strides);
            Tensor::from_vec(data, [3, total])?.to_device(dev)?
        };
        let mut cache = self.anchor_cache.write().expect("anchor_cache poisoned");
        if let Some(existing) = promote_lru(&mut cache, key) {
            return Ok(existing);
        }
        if cache.len() >= ANCHOR_CACHE_CAPACITY {
            cache.remove(0);
        }
        cache.push((key, tbl.clone()));
        Ok(tbl)
    }

    /// Refine dense head outputs `(box_raw, cls_raw, iou_raw)` using `[P3, P4, P5]` pyramid features
    /// and input spatial size `(img_h, img_w)`, scattering top-K residual updates back into the dense
    /// tensors via `scatter_add`.
    pub fn refine(
        &self,
        feats: [&Tensor; 3],
        box_raw: &Tensor,
        cls_raw: &Tensor,
        iou_raw: Option<&Tensor>,
        img_h: usize,
        img_w: usize,
    ) -> Result<(Tensor, Tensor, Option<Tensor>)> {
        let out = self.refine_with_train(feats, box_raw, cls_raw, iou_raw, img_h, img_w, None)?;
        Ok((out.box_raw, out.cls_raw, out.iou_raw))
    }

    /// [`SparseQueryRefiner::refine`] with optional training-only intermediate-layer auxiliary outputs
    /// (`x_1 .. x_{L-1}`) and Contrastive Denoising Training (CDN).
    ///
    /// When `train_ctx` is `None` or autograd is disabled (`!folo_core::is_grad_enabled()`), executes
    /// the exact inference/baseline path with zero extra compute or allocations.
    #[allow(clippy::too_many_arguments)]
    pub fn refine_with_train(
        &self,
        feats: [&Tensor; 3],
        box_raw: &Tensor,
        cls_raw: &Tensor,
        iou_raw: Option<&Tensor>,
        img_h: usize,
        img_w: usize,
        train_ctx: Option<&SparseTrainContext<'_>>,
    ) -> Result<SparseRefineOutput> {
        let active_ctx = folo_core::is_grad_enabled().then_some(train_ctx).flatten();
        self.refine_with_train_inner(feats, box_raw, cls_raw, iou_raw, img_h, img_w, active_ctx)
    }

    /// Sample 9-point multi-scale `[p3, p4, p5]` features and 7-D box geometry for `n_q` queries,
    /// returning the concatenated `[B, n_q, 27·d_s + 7]` tensor in `F32` (outside autocast).
    #[allow(clippy::too_many_arguments)]
    fn sample_query_inputs(
        &self,
        [p3, p4, p5]: [&Tensor; 3],
        boxes: &sample::TopkBoxes,
        max_cls: &Tensor,
        iou: &Tensor,
        n_q: usize,
        (img_h, img_w): (f32, f32),
    ) -> Result<Tensor> {
        let (px, py) = canonical_9pt_coords(boxes)?;
        let [s3, s4, s5] = [
            sample_9pt_level(p3, &px, &py, self.strides[0], n_q)?,
            sample_9pt_level(p4, &px, &py, self.strides[1], n_q)?,
            sample_9pt_level(p5, &px, &py, self.strides[2], n_q)?,
        ];
        let geom = box_geometry_embedding(boxes, max_cls, iou, img_h, img_w)?;
        Ok(Tensor::cat(&[&s3, &s4, &s5, &geom], 2)?)
    }

    /// Inject refreshed projected query features `q_ref` through the zero-init LayerScale gate `iter_gamma{li}`.
    pub(super) fn apply_iter_gamma(&self, li: usize, q: &Tensor, q_ref: &Tensor) -> Result<Tensor> {
        Ok(folo_core::with_autocast(false, || -> folo_core::Result<Tensor> {
            let gamma = to_f32(self.iter_gammas[li].clone())?.reshape([1, 1, self.d_q])?;
            q.add(&q_ref.mul(&gamma)?)
        })?)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn refine_with_train_inner(
        &self,
        feats: [&Tensor; 3],
        box_raw: &Tensor,
        cls_raw: &Tensor,
        iou_raw: Option<&Tensor>,
        img_h: usize,
        img_w: usize,
        train_ctx: Option<&SparseTrainContext<'_>>,
    ) -> Result<SparseRefineOutput> {
        let (b, ch_box, a) = box_raw.dims3()?;
        let (b_c, nc, a_c) = cls_raw.dims3()?;
        if ch_box != 4 * self.reg_max || nc != self.num_classes || b != b_c || a != a_c {
            return Err(Error::Invalid(format!(
                "SparseQueryRefiner: box_raw {:?} / cls_raw {:?} mismatch expected [B, {}, A] / [B, {}, A]",
                box_raw.dims(),
                cls_raw.dims(),
                4 * self.reg_max,
                self.num_classes
            )));
        }
        if let Some(iou) = iou_raw
            && iou.dims() != [b, 1, a]
        {
            return Err(Error::Invalid(format!(
                "SparseQueryRefiner: iou_raw {:?} does not match [{b}, 1, {a}]",
                iou.dims()
            )));
        }
        let mut level_hw = [(0usize, 0usize); 3];
        let mut anchor_sum = 0usize;
        for (l, feat) in feats.iter().enumerate() {
            let (fb, fc, fh, fw) = feat.dims4()?;
            if fb != b || fc != self.in_channels[l] {
                return Err(Error::Invalid(format!(
                    "SparseQueryRefiner: level {l} feat {:?} mismatch expected [{b}, {}, H, W]",
                    feat.dims(),
                    self.in_channels[l]
                )));
            }
            level_hw[l] = (fh, fw);
            anchor_sum += fh * fw;
        }
        if anchor_sum != a {
            return Err(Error::Invalid(format!(
                "SparseQueryRefiner: pyramid anchor count {anchor_sum} != head anchors {a}"
            )));
        }
        if a == 0 {
            return Ok(SparseRefineOutput {
                box_raw: box_raw.clone(),
                cls_raw: cls_raw.clone(),
                iou_raw: iou_raw.cloned(),
                train: SparseTrainOutputs::default(),
            });
        }

        let dev = box_raw.device();
        let (box_dt, cls_dt) = (box_raw.dtype(), cls_raw.dtype());
        let k_eff = self.k.min(a);
        let (img_hf, img_wf) = (img_h.max(1) as f32, img_w.max(1) as f32);
        let active_cdn = train_ctx.and_then(|c| c.cdn.as_ref()).filter(|c| c.cdn_gain > 0.0);
        let want_aux = train_ctx.is_some_and(|c| c.want_aux_layers) && self.layers.len() >= 2;

        // 1. Compress [P3, P4, P5] with 1x1 projections into d_s = d_q / 4 channels (F32).
        let p3 = conv_f32(&self.proj_p3, feats[0])?;
        let p4 = conv_f32(&self.proj_p4, feats[1])?;
        let p5 = conv_f32(&self.proj_p5, feats[2])?;

        // 2. Promote logits to F32 and select top-K proposals per image (detached indices).
        let box_f32 = to_f32(box_raw.clone())?;
        let cls_f32 = to_f32(cls_raw.clone())?;
        let iou_f32 = iou_raw.map(|t| to_f32(t.clone())).transpose()?;

        let max_cls_all = cls_f32.max(1, false)?;
        let idx_u32 = folo_core::with_no_grad(|| -> folo_core::Result<Tensor> {
            let (_, topk_idx) = max_cls_all.topk(k_eff, true)?;
            topk_idx.to_dtype(DType::U32)
        })?;
        let topk_max_cls = max_cls_all.gather(1, &idx_u32)?;
        let topk_iou = match &iou_f32 {
            Some(ir) => ir.reshape([b, a])?.gather(1, &idx_u32)?,
            None => Tensor::zeros_with([b, k_eff], DType::F32, dev)?,
        };
        let idx_box = idx_u32.unsqueeze(1)?.broadcast_to([b, ch_box, k_eff])?.contiguous()?;
        let topk_box_raw = box_f32.gather(2, &idx_box)?;

        // 3. Differentiable top-K DFL decode + 9-point multi-scale bilinear sampling + geometry embedding.
        let bins = self.bins_on(dev)?;
        let anchors_tbl = self.cached_anchors(dev, level_hw)?;
        let (boxes, q_in) = folo_core::with_autocast(false, || -> Result<_> {
            let boxes = decode_topk_boxes(
                &topk_box_raw,
                &anchors_tbl,
                &idx_u32,
                &bins,
                self.reg_max,
                self.dfl_margin,
                img_hf,
                img_wf,
            )?;
            let q_in = self.sample_query_inputs(
                [&p3, &p4, &p5],
                &boxes,
                &topk_max_cls,
                &topk_iou,
                k_eff,
                (img_hf, img_wf),
            )?;
            Ok((boxes, q_in))
        })?;

        // 3b. Training-only Contrastive Denoising branch reusing compressed [p3, p4, p5].
        let cdn_loss = active_cdn
            .map(|cdn_in| cdn::run_cdn_branch(self, &p3, &p4, &p5, level_hw, &bins, img_hf, img_wf, cdn_in))
            .transpose()?;
        let iter_feats = if self.iterative {
            Some((p3, p4, p5))
        } else {
            drop((p3, p4, p5));
            None
        };

        let mut q = lin_f32(&self.query_proj, &q_in)?;

        // 4. L Geometry-Biased Self-Attention + FFN decoder layers (collecting intermediate x_1..x_{L-1}
        //    strictly when intermediate auxiliary deep supervision is requested, and optionally re-sampling
        //    9-point [P3, P4, P5] features + refreshing geometry at each intermediate layer's updated boxes).
        let mut aux_states: Vec<(Tensor, Option<(Tensor, Tensor)>)> =
            if want_aux { Vec::with_capacity(self.layers.len() - 1) } else { Vec::new() };
        if !self.layers.is_empty() {
            let mut cur_boxes = boxes;
            let mut boxes_xyxy = None;
            let mut geo_rel = None;
            let last_idx = self.layers.len() - 1;
            for (li, blk) in self.layers.items().iter().enumerate() {
                q = blk.forward_with_topk_boxes_and_mask(
                    &q,
                    &cur_boxes,
                    &mut boxes_xyxy,
                    &mut geo_rel,
                    None,
                )?;
                if li < last_idx {
                    if self.iterative {
                        let q_mid = layer_norm_f32(&self.out_norm, &q)?;
                        let d_box_mid = lin_f32(&self.delta_box, &q_mid)?.transpose(1, 2)?.contiguous()?;
                        if want_aux {
                            aux_states.push((q.clone(), Some((q_mid, d_box_mid.clone()))));
                        }
                        let (rp3, rp4, rp5) =
                            iter_feats.as_ref().expect("iterative keeps compressed pyramid");
                        let (next_q_in, next_boxes) = folo_core::with_autocast(false, || -> Result<_> {
                            let cur_box_k = topk_box_raw.add(&d_box_mid)?;
                            let next_boxes = decode_topk_boxes(
                                &cur_box_k,
                                &anchors_tbl,
                                &idx_u32,
                                &bins,
                                self.reg_max,
                                self.dfl_margin,
                                img_hf,
                                img_wf,
                            )?;
                            let next_q_in = self.sample_query_inputs(
                                [rp3, rp4, rp5],
                                &next_boxes,
                                &topk_max_cls,
                                &topk_iou,
                                k_eff,
                                (img_hf, img_wf),
                            )?;
                            Ok((next_q_in, next_boxes))
                        })?;
                        let q_ref = lin_f32(&self.query_proj, &next_q_in)?;
                        q = self.apply_iter_gamma(li, &q, &q_ref)?;
                        cur_boxes = next_boxes;
                        boxes_xyxy = None;
                        geo_rel = None;
                    } else if want_aux {
                        aux_states.push((q.clone(), None));
                    }
                }
            }
        }
        drop(iter_feats);

        // 5. Shared Pre-LN + zero-init residual heads + scatter_add back into dense tensors.
        let idx_cls = folo_core::with_autocast(false, || -> folo_core::Result<Tensor> {
            idx_u32.unsqueeze(1)?.broadcast_to([b, nc, k_eff])?.contiguous()
        })?;
        let idx_iou =
            iou_f32.as_ref().map(|_| folo_core::with_autocast(false, || idx_u32.unsqueeze(1))).transpose()?;
        let project_and_scatter = |q_state: &Tensor,
                                   pre: Option<(Tensor, Tensor)>|
         -> Result<(Tensor, Tensor, Option<Tensor>)> {
            let (q_out, d_box) = match pre {
                Some((q_mid, d_box_mid)) => (q_mid, d_box_mid),
                None => {
                    let q_out = layer_norm_f32(&self.out_norm, q_state)?;
                    let d_box = lin_f32(&self.delta_box, &q_out)?.transpose(1, 2)?.contiguous()?;
                    (q_out, d_box)
                }
            };
            let d_cls = lin_f32(&self.delta_cls, &q_out)?.transpose(1, 2)?.contiguous()?;
            let d_iou = match (&self.delta_iou, &iou_f32) {
                (Some(head), Some(_)) => Some(lin_f32(head, &q_out)?.transpose(1, 2)?.contiguous()?),
                _ => None,
            };
            let (box_ref, cls_ref, iou_ref) = folo_core::with_autocast(false, || -> folo_core::Result<_> {
                let box_ref = box_f32.scatter_add(2, &idx_box, &d_box)?;
                let cls_ref = cls_f32.scatter_add(2, &idx_cls, &d_cls)?;
                let iou_ref = match (&iou_f32, d_iou, &idx_iou) {
                    (Some(ir), Some(di), Some(ii)) => Some(ir.scatter_add(2, ii, &di)?),
                    (Some(ir), _, _) => Some(ir.clone()),
                    (None, _, _) => None,
                };
                Ok((box_ref, cls_ref, iou_ref))
            })?;
            Ok((box_ref, cls_ref, iou_ref))
        };

        let mut aux_layers = Vec::with_capacity(aux_states.len());
        for (q_aux, pre) in aux_states {
            aux_layers.push(project_and_scatter(&q_aux, pre)?);
        }
        let (box_ref, cls_ref, iou_ref) = project_and_scatter(&q, None)?;

        let box_out = to_dtype_if_needed(box_ref, box_dt)?;
        let cls_out = to_dtype_if_needed(cls_ref, cls_dt)?;
        let iou_out = match (iou_ref, iou_raw) {
            (Some(r), Some(orig)) => Some(to_dtype_if_needed(r, orig.dtype())?),
            _ => None,
        };
        Ok(SparseRefineOutput {
            box_raw: box_out,
            cls_raw: cls_out,
            iou_raw: iou_out,
            train: SparseTrainOutputs { aux_layers, cdn_loss },
        })
    }
}

impl Module for SparseQueryRefiner {
    fn visit_tensors(&self, f: &mut dyn FnMut(&str, &Tensor, TensorKind)) {
        for (i, gamma) in self.iter_gammas.iter().enumerate() {
            f(&format!("iter_gamma{i}"), gamma, TensorKind::Parameter);
        }
    }

    fn visit_children(&self, f: &mut dyn FnMut(&str, &dyn Module)) {
        f("proj_p3", &self.proj_p3);
        f("proj_p4", &self.proj_p4);
        f("proj_p5", &self.proj_p5);
        f("query_proj", &self.query_proj);
        self.layers.visit_children(f);
        f("out_norm", &self.out_norm);
        f("delta_box", &self.delta_box);
        f("delta_cls", &self.delta_cls);
        if let Some(d_iou) = &self.delta_iou {
            f("delta_iou", d_iou);
        }
    }
}

impl Fuse for SparseQueryRefiner {
    fn fuse_(&mut self) -> Result<()> {
        Ok(())
    }
}

/// Combined training-mode forward result returned by [`super::FoloV2Model::forward_sparse_train`].
pub struct SparseTrainingPassV2 {
    /// Main head outputs (`o2m`, optional `o2o`, optional `iou_raw`, optional FDR/pre-sparse `aux_box_raw`).
    pub output: super::HeadOutputV2,
    /// Training-only `SparseQueryRefiner` intermediate layer outputs and optional CDN loss.
    pub sparse: SparseTrainOutputs,
    /// Optional `[P3_head, P4_head, P5_head]` neck pyramid (returned when `want_pyramid` is true).
    pub neck_pyramid: Option<[Tensor; 3]>,
    /// Optional `[P3, P4, P5]` backbone taps (returned when `want_backbone` is true).
    pub backbone_taps: Option<[Tensor; 3]>,
    /// Optional intermediate `LazyAlignHead` features for CrossKD (when `want_cross` is true).
    pub cross_features: Option<super::CrossKdFeatures>,
}

impl super::FoloV2Model {
    pub(super) fn apply_sparse_eval(
        &self,
        feats: [&Tensor; 3],
        box_raw: Tensor,
        cls_raw: Tensor,
        iou_raw: Option<Tensor>,
        h: usize,
        w: usize,
    ) -> Result<(Tensor, Tensor, Option<Tensor>)> {
        let Some(sparse) = &self.head.sparse else {
            return Ok((box_raw, cls_raw, iou_raw));
        };
        sparse.refine(feats, &box_raw, &cls_raw, iou_raw.as_ref(), h, w)
    }

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub(super) fn apply_sparse_train_with_ctx(
        &self,
        feats: [&Tensor; 3],
        box_raw: Tensor,
        cls_raw: Tensor,
        iou_raw: Option<Tensor>,
        aux_box_raw: &mut Vec<Tensor>,
        o2o: Option<(Tensor, Tensor, Option<Tensor>)>,
        h: usize,
        w: usize,
        sparse_ctx: Option<&SparseTrainContext<'_>>,
    ) -> Result<(Tensor, Tensor, Option<Tensor>, Option<(Tensor, Tensor)>, SparseTrainOutputs)> {
        let Some(sparse) = &self.head.sparse else {
            return Ok((
                box_raw,
                cls_raw,
                iou_raw,
                o2o.map(|(b, c, _)| (b, c)),
                SparseTrainOutputs::default(),
            ));
        };
        aux_box_raw.push(box_raw.clone());
        let active_ctx = sparse_ctx.filter(|_| folo_core::is_grad_enabled());
        let refined =
            sparse.refine_with_train(feats, &box_raw, &cls_raw, iou_raw.as_ref(), h, w, active_ctx)?;
        let o2o_ref = match o2o {
            Some((ob, oc, oi)) => {
                let detach = self.head.o2o_detach && folo_core::is_grad_enabled();
                let detached;
                let o2o_feats = if detach {
                    detached = feats.map(Tensor::detach);
                    [&detached[0], &detached[1], &detached[2]]
                } else {
                    feats
                };
                // Match eval O2O conditioning when `iou_head` is active: use O2O's own `oi` (from
                // `fdr_cls_ctx` recomputation) or fall back to pre-sparse `iou_raw` (detached when
                // `o2o_detach` is active), while still discarding refined IoU logits for O2O.
                let o2o_iou =
                    oi.or_else(|| iou_raw.as_ref().map(|t| if detach { t.detach() } else { t.clone() }));
                let (ob_ref, oc_ref, _) = sparse.refine(o2o_feats, &ob, &oc, o2o_iou.as_ref(), h, w)?;
                Some((ob_ref, oc_ref))
            }
            None => None,
        };
        Ok((refined.box_raw, refined.cls_raw, refined.iou_raw, o2o_ref, refined.train))
    }

    /// Run one training forward pass with opt-in `SparseQueryRefiner` intermediate-layer auxiliary
    /// supervision and/or Contrastive Denoising Training (CDN), alongside any combination of
    /// `AuxBackboneHead`, CWD/VFM neck distillation, and CrossKD with zero redundant compute.
    pub fn forward_sparse_train(
        &self,
        x: &Tensor,
        want_backbone: bool,
        want_pyramid: bool,
        want_cross: bool,
        sparse_ctx: &SparseTrainContext<'_>,
    ) -> Result<SparseTrainingPassV2> {
        let run = || -> Result<SparseTrainingPassV2> {
            let (h, w) = self.check_input(x)?;
            let (neck_pyr, backbone_taps) = self.forward_features_inner(x, want_backbone)?;
            let feats = [&neck_pyr[0], &neck_pyr[1], &neck_pyr[2]];
            let (output, cross_features, sparse) = if want_cross {
                let (o, c, sp) = self.cross_head_from_features_with_sparse(feats, h, w, Some(sparse_ctx))?;
                (o, Some(c), sp)
            } else {
                let (o, sp) =
                    self.head_from_features_with_sparse(feats, h, w, self.head_mode(), Some(sparse_ctx))?;
                (o, None, sp)
            };
            Ok(SparseTrainingPassV2 {
                output,
                sparse,
                neck_pyramid: want_pyramid.then_some(neck_pyr),
                backbone_taps,
                cross_features,
            })
        };
        if x.device().is_cpu() { folo_core::cpu::in_pool(run) } else { run() }
    }
}
